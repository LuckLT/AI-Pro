import os, h5py, shutil
import numpy as np 
import nibabel as nib
import cv2 as cv2
import SimpleITK as sitk
from skimage.measure import label as measurelabel
from scipy.ndimage import label
from monai import transforms, data
from scipy import ndimage

# classification preprocessing
def _get_transform():
    train_transform = transforms.Compose(
        [
            transforms.LoadImaged(keys=["T2W", "DWI", "ADC", "label"]),
            transforms.EnsureChannelFirstd(keys=["T2W", "DWI", "ADC", "label"]),
            transforms.Orientationd(keys=["T2W", "DWI", "ADC", "label"], axcodes="RAI"),
            transforms.Spacingd(keys=["T2W", "DWI", "ADC", "label"], pixdim=(0.5, 0.5, 3), mode=("bilinear","bilinear", "bilinear", "nearest")),
            transforms.ToTensord(keys=["T2W", "DWI", "ADC", "label"]),
        ]
        )
    return train_transform

def find_bbox_center(seg):
    x_start, x_end = np.where(np.any(seg, axis=(1, 2)))[0][[0, -1]]
    y_start, y_end = np.where(np.any(seg, axis=(0, 2)))[0][[0, -1]]
    z_start, z_end = np.where(np.any(seg, axis=(0, 1)))[0][[0, -1]]

    x_center = (x_start + x_end) // 2
    y_center = (y_start + y_end) // 2
    # z_center = (z_start + z_end) // 2
    
    x_size, y_size = 64, 64

    x_start, x_end = max(0, x_center-x_size), min(seg.shape[0], x_center+x_size)
    y_start, y_end = max(0, y_center-y_size), min(seg.shape[1], y_center+y_size)
    
    # x_start, x_end = max(0, x_start-5), min(seg.shape[0], x_end+5)
    # y_start, y_end = max(0, y_start-5), min(seg.shape[1], y_end+5)
    z_start, z_end = max(0, z_start-1), min(seg.shape[2], z_end+1)

    return (x_start, x_end, y_start, y_end, z_start, z_end)

def getLargestCC(segmentation):
    labels = measurelabel(segmentation)
    assert( labels.max() != 0 ) # assume at least 1 CC
    largestCC = labels == np.argmax(np.bincount(labels.flat)[1:])+1
    return largestCC

def keep_largest_component(segmentation, labels):
    mask = np.zeros_like(segmentation, dtype=np.uint8) # don't change the input
    for l in labels:
        segmentation_l = (segmentation == l)
        segmentation_l_LCC = getLargestCC(segmentation_l)
        mask[segmentation_l_LCC == True] = l 
    return mask

def preprocessing_cls(save_root, datalist):

    transform = _get_transform()
    ds = data.Dataset(data=datalist, transform=transform)
    norm_function = transforms.NormalizeIntensity(nonzero=True, channel_wise=True)

    for item in ds:
        adc = item['ADC'][0]
        t2w = item['T2W'][0]
        dwi = item['DWI'][0]
        mask = item['label'][0]

        mask = keep_largest_component(mask, [1])
        x_start, x_end, y_start, y_end, z_start, z_end = find_bbox_center(mask)


        crop_adc  = adc[x_start:x_end, y_start:y_end, z_start:z_end]
        crop_t2w  = t2w[x_start:x_end, y_start:y_end, z_start:z_end]
        crop_dwi  = dwi[x_start:x_end, y_start:y_end, z_start:z_end]
        crop_mask = mask[x_start:x_end, y_start:y_end, z_start:z_end]   

        crop_adc = norm_function(crop_adc)
        crop_t2w = norm_function(crop_t2w)
        crop_dwi = norm_function(crop_dwi)
        

        crop_adc = ndimage.zoom(crop_adc,zoom=(1, 1, 12/crop_adc.shape[-1]))
        crop_t2w = ndimage.zoom(crop_t2w,zoom=(1, 1, 12/crop_t2w.shape[-1]))
        crop_dwi = ndimage.zoom(crop_dwi,zoom=(1, 1, 12/crop_dwi.shape[-1]))
        crop_mask  = ndimage.zoom(crop_mask,zoom=(1, 1, 12/crop_mask.shape[-1]), mode="nearest")

        crop_img = np.concatenate([crop_t2w, crop_dwi, crop_adc], axis=-1)
        print(item['T2W_meta_dict']['filename_or_obj'], crop_img.shape, np.max(crop_mask), (np.max(crop_adc), np.max(crop_t2w), np.max(crop_dwi)), (crop_adc.shape, crop_t2w.shape, crop_dwi.shape))
        # name = item['T2W_meta_dict']['filename_or_obj'].split('\\')[-2].split('_')[0]
        name = item['T2W_meta_dict']['filename_or_obj'].split('/')[-2].split('_')[0]
        # name = item['T2W_meta_dict']['filename_or_obj']
        np.savez(os.path.join(save_root, name+'.npz'), img=crop_img, mask=crop_mask)

    prefix = '/'.join(save_root.split('/')[:-1])
    T2W = os.path.join(prefix,"T2W")
    DWI = os.path.join(prefix,"DWI")
    ADC = os.path.join(prefix,"ADC")
    T2W_DWI = os.path.join(prefix,"T2W_DWI")
    T2W_ADC = os.path.join(prefix,"T2W_ADC")
    DWI_ADC = os.path.join(prefix,"DWI_ADC")

    os.makedirs(T2W,exist_ok=True)
    os.makedirs(DWI,exist_ok=True)
    os.makedirs(ADC,exist_ok=True)
    os.makedirs(T2W_DWI,exist_ok=True)
    os.makedirs(T2W_ADC,exist_ok=True)
    os.makedirs(DWI_ADC,exist_ok=True)

    name_list = sorted(os.listdir(save_root))
    for name in name_list:
        item = np.load(os.path.join(save_root, name))
        img = item['img']
        single_mask = item['mask'][...,:12]
        two_mask = item['mask'][...,:24]

        t2w = img[...,:12]
        dwi = img[...,12:24]
        adc = img[...,24:36]

        t2w_dwi = np.concatenate([t2w, dwi], axis=-1)
        t2w_adc = np.concatenate([t2w, adc], axis=-1)
        dwi_adc = np.concatenate([dwi, adc], axis=-1)

        # save the different modalitys
        np.savez(os.path.join(T2W, name), img=t2w, mask=single_mask)
        np.savez(os.path.join(DWI, name), img=dwi, mask=single_mask)
        np.savez(os.path.join(ADC, name), img=adc, mask=single_mask)

        np.savez(os.path.join(T2W_DWI, name), img=t2w_dwi, mask=two_mask)
        np.savez(os.path.join(T2W_ADC, name), img=t2w_adc, mask=two_mask)
        np.savez(os.path.join(DWI_ADC, name), img=dwi_adc, mask=two_mask)
        print(name, 'is move to all modality')

def cls_processing(aligned_root, preprocessing_root):
    # label_root = os.path.join(preprocessing_root, 'CLS')
    label_root = preprocessing_root + '/' + 'CLS'
    # preprocessing_root = os.path.join(preprocessing_root, 'CLS', 'ALL')
    preprocessing_root = preprocessing_root + '/' + 'CLS' + '/' + 'ALL'
    os.makedirs(preprocessing_root, exist_ok=True)
    name_list = os.listdir(aligned_root)
    datalist = []
    for name in name_list:
        # sample = {"label": os.path.join(aligned_root, name, f'{name}_T2W_gt.nii.gz')}
        sample = {"label": aligned_root + '/' + name + '/' + f'{name}_T2W_gt.nii.gz'}
        for modality in ["T2W", "ADC", "DWI"]:
            # sample[modality] = os.path.join(aligned_root, name, f'{name}_{modality}.nii.gz')
            sample[modality] = aligned_root + '/' + name + '/'+ f'{name}_{modality}.nii.gz'
        datalist.append(sample)
    preprocessing_cls(preprocessing_root, datalist)

# segmentation preprocessing
def normalize(img_):
    #img_[img_>=250] = 250
    #img_[img_<=-200] = -200
    mean = np.mean(img_)
    std = np.std(img_)
    # mean = -0.29790374886599763
    # std = 0.29469745653088375
    img_ = (img_ - mean) / std
    max_ = np.max(img_)
    min_ = np.min(img_)
    img_ = (img_ - min_) / (max_ - min_ + 1e-9)
    img_ = img_ * 2 - 1
    return img_

def read_nii(name):
    data = sitk.ReadImage(name)
    data = sitk.GetArrayFromImage(data)
    data = np.transpose(data, (1, 2, 0))
    return data

def round2mask(t2w_gt):
    new_t2w = (t2w_gt==0) + (t2w_gt>1)
    mask = np.zeros_like(new_t2w)
    for z in range(new_t2w.shape[-1]):
        labels, nb = label(new_t2w[...,z])
        for idx in range(1, nb+1):
            if idx == 2:
                mask[...,z] = (labels == idx)
    mask = ndimage.binary_dilation(mask, iterations=1)
    return mask

def get_bbox(seg:np.ndarray):
    x_start, x_end = np.where(np.any(seg, axis=(1, 2)))[0][[0, -1]]
    y_start, y_end = np.where(np.any(seg, axis=(0, 2)))[0][[0, -1]]

    x_center = (x_start + x_end) // 2
    y_center = (y_start + y_end) // 2

    return x_center, y_center

def get_zoom_image(org_image:np.ndarray, centers, widths, mode="constant", order=3):
    """
    zoom image in into 224 * 224 * z
    """
    x_start, x_end = max(0,centers[0]-widths[0]), min(org_image.shape[0], centers[0]+widths[0])
    y_start, y_end = max(0,centers[1]-widths[1]), min(org_image.shape[1], centers[1]+widths[1])

    crop_image = org_image[x_start:x_end,y_start:y_end,...]
    x,y,_ = crop_image.shape
    zoom_image = ndimage.zoom(crop_image,zoom=(224/x, 224/y, 1),mode=mode,order=order)
    return zoom_image

def get_single_case(aligned_root, name):
    prostate_mask = read_nii(os.path.join(aligned_root, name, name+"_T2W_gt.nii.gz"))
    prostate_mask = (prostate_mask >= 1)

    t2w = read_nii(os.path.join(aligned_root, name, name+ "_T2W.nii.gz"))
    dwi = read_nii(os.path.join(aligned_root, name, name+ "_DWI.nii.gz"))
    adc = read_nii(os.path.join(aligned_root, name, name+ "_ADC.nii.gz"))
    t2w = normalize(t2w)
    dwi = normalize(dwi)
    adc = normalize(adc)

    original_x, original_y, original_z = t2w.shape
    ROI_ratio = 0.6
    widths  = (int(original_x * ROI_ratio) // 2, int(original_y * ROI_ratio) // 2)
    centers = get_bbox(prostate_mask)

    zoom_t2w = get_zoom_image(t2w, centers, widths)
    zoom_dwi = get_zoom_image(dwi, centers, widths)
    zoom_adc = get_zoom_image(adc, centers, widths)

    zoom_t2w_gt = np.zeros_like(zoom_t2w)
    zoom_adc_gt = np.zeros_like(zoom_adc)
    zoom_dwi_gt = np.zeros_like(zoom_dwi)

    return zoom_t2w, zoom_adc, zoom_dwi, zoom_t2w_gt, zoom_adc_gt, zoom_dwi_gt, centers

def seg_processing(aligned_root, preprocessing_root):
    # preprocessing_root = os.path.join(preprocessing_root, 'SEG')
    preprocessing_root = preprocessing_root + '/' + 'SEG'
    os.makedirs(preprocessing_root, exist_ok=True)
    name_list = os.listdir(aligned_root)
    for idx, name in enumerate(name_list):
        zoom_t2w, zoom_adc, zoom_dwi, zoom_t2w_gt, zoom_adc_gt, zoom_dwi_gt, centers = get_single_case(aligned_root, name)
        img = np.stack([zoom_t2w, zoom_dwi, zoom_adc], axis=0)
        mask = np.stack([zoom_t2w_gt, zoom_dwi_gt, zoom_adc_gt], axis=0)

        # np.savez(os.path.join(preprocessing_root, name), img=img, mask=mask, centers=centers)
        np.savez(preprocessing_root + '/' + name, img=img, mask=mask, centers=centers)
        print(f"{idx+1}/{len(name_list)} ||", name, img.shape, mask.shape, 'done')

# get lesion h5 file
def lesion_h5file(wenao_root):
    path_list = os.listdir(wenao_root)
    try:
        os.remove(r'./test.txt')
    except:
        print("")
        
    for idx in range(len(path_list)):
        slice_name = path_list[idx].split('_')[0]
        # img_path = os.path.join(wenao_root, slice_name, 'T2W.nii.gz')
        img_path = wenao_root+'/'+slice_name +'/'+ 'T2W.nii.gz'
        img_sitk = sitk.ReadImage(img_path)
        img_T2W = sitk.GetArrayFromImage(img_sitk)
        
        # img_path = os.path.join(wenao_root, slice_name, 'DWI.nii.gz')
        img_path = wenao_root+'/'+slice_name +'/'+ 'DWI.nii.gz'
        img_sitk = sitk.ReadImage(img_path)
        img_DWI = sitk.GetArrayFromImage(img_sitk)
        
        # img_path = os.path.join(wenao_root, slice_name, 'ADC.nii.gz')
        img_path = wenao_root+'/'+slice_name +'/'+ 'ADC.nii.gz'
        img_sitk = sitk.ReadImage(img_path)
        img_ADC = sitk.GetArrayFromImage(img_sitk)
        
        gt = np.zeros(img_ADC.shape)
        
        DWI_gt = np.zeros(img_ADC.shape)
        ADC_gt = np.zeros(img_ADC.shape)
        Con_gt = np.zeros(img_ADC.shape)
        
        # gt_path = os.path.join(wenao_root, slice_name, 'T2W_PZ_pre.nii.gz')
        gt_path = wenao_root+'/'+slice_name +'/'+  'T2W_PZ_pre.nii.gz'
        gt_sitk = sitk.ReadImage(gt_path)
        PZ_gt = sitk.GetArrayFromImage(gt_sitk)
        
        img_resize = np.zeros((img_T2W.shape[0],3,224,224))
        gt_resize = np.zeros((img_T2W.shape[0],5,224,224))

        for num in range(len(img_T2W)):
            img_resize[num,0] = img_T2W[num]
            img_resize[num,1] = img_DWI[num]
            img_resize[num,2] = img_ADC[num]
            gt_resize[num,0] = gt[num]
            gt_resize[num,1] = DWI_gt[num]
            gt_resize[num,2] = ADC_gt[num]
            gt_resize[num,3] = Con_gt[num]
            gt_resize[num,4] = PZ_gt[num]
        
        # f = h5py.File(os.path.join(wenao_root, slice_name, 'data_con.npy.h5'), 'w')
        f = h5py.File(wenao_root+'/'+slice_name +'/'+  'data_con.npy.h5', 'w')
        f['image'] = img_resize
        f['label'] = gt_resize
        f.close()
        save_info = wenao_root + '/' + slice_name + '/'
        with open('./test.txt','a') as fp:
            fp.write(save_info+'\n')
            fp.close()

# change wenao prediction
def change_spacing(wenao_root, tiantian_root):
    case_list = os.listdir(tiantian_root)
    for case in case_list:
        # t2w_case = nib.load(os.path.join(tiantian_root, case, case+"_T2W.nii.gz"))
        t2w_case = nib.load(tiantian_root + '/' + case + '/'+ case+"_T2W.nii.gz")
        # pred_mask = nib.load(os.path.join(wenao_root, case, "T2W_PZ_raw.nii.gz" )).get_fdata()
        pred_mask = nib.load(wenao_root + '/' + case+ '/'+ "T2W_PZ_raw.nii.gz").get_fdata()
        # save_name = os.path.join(tiantian_root, case, case+"_T2W_gt.nii.gz")
        save_name = tiantian_root + '/' + case + '/'+ case+"_T2W_gt.nii.gz"
        nib.save(
            nib.Nifti1Image(pred_mask.astype(np.uint8), affine=t2w_case.affine, header=t2w_case.header), save_name
        )
        print(case, 'done')

if __name__ == "__main__":
    from utils import *
    
    lesion_h5file(WENAO_ROOT)

    print("="*20, end='\t')
    print("Start to do alighment for organ segmentation.")
    change_spacing(WENAO_ROOT, TIANTIAN_ROOT)
    
    print("="*20, end='\t')
    print("Start to do pre-processing for classification.")
    cls_processing(TIANTIAN_ROOT, QIXIN_ROOT)

    print("="*20, end='\t')
    print("Start to do pre-processing for lesion segmentation.")
    seg_processing(TIANTIAN_ROOT, QIXIN_ROOT)
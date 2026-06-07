import os
import glob
import torch
import importlib
import nibabel as nib
from configs import default_argument_parser
from data.get_util import get_logger
from data.utils import get_test_loaders
from models import create_model
from util.evaluation import evaluate_3D, evaluate_slice, dice_brats
import numpy as np
from tempfile import TemporaryDirectory

eval_dice = False

def _get_predictor(model, output_dir, config):
    predictor_config = config.get('predictor', {})
    class_name = predictor_config.get('name', 'StandardPredictor')

    m = importlib.import_module('models.predictor')
    predictor_class = getattr(m, class_name)

    return predictor_class(model, output_dir, config, **predictor_config)

def __percentile_clip(input_tensor, reference_tensor=None, p_min=0.5, p_max=99.5, strictlyPositive=True):
        """Normalizes a tensor based on percentiles. Clips values below and above the percentile.
        Percentiles for normalization can come from another tensor.

        Args:
            input_tensor (torch.Tensor): Tensor to be normalized based on the data from the reference_tensor.
                If reference_tensor is None, the percentiles from this tensor will be used.
            reference_tensor (torch.Tensor, optional): The tensor used for obtaining the percentiles.
            p_min (float, optional): Lower end percentile. Defaults to 0.5.
            p_max (float, optional): Upper end percentile. Defaults to 99.5.
            strictlyPositive (bool, optional): Ensures that really all values are above 0 before normalization. Defaults to True.

        Returns:
            torch.Tensor: The input_tensor normalized based on the percentiles of the reference tensor.
        """
        if(reference_tensor == None):
            reference_tensor = input_tensor
        v_min, v_max = np.percentile(reference_tensor, [p_min,p_max]) #get p_min percentile and p_max percentile

        if( v_min < 0 and strictlyPositive): #set lower bound to be 0 if it would be below
            v_min = 0
        output_tensor = np.clip(input_tensor,v_min,v_max) #clip values to percentiles from reference_tensor
        output_tensor = (output_tensor - v_min)/(v_max-v_min) #normalizes values to [0;1]

        return output_tensor

def fets_infer(ori_path, subject, target_modality, pred_img):
    os.makedirs(os.path.join(tmp_path, 'inference', 'subject'), exist_ok=True)
    # for modality in ['t1', 't2', 'flair', 't1ce']:
    for modality in ['t1c', 't1n', 't2f', 't2w']:
        in_path = os.path.join(ori_path, subject, subject+f'-{modality}.nii.gz')
        modality = modality.replace('t1c', 't1gd').replace('t1n', 't1').replace('t2f', 'flair').replace('t2w', 't2')
        out_path = os.path.join(tmp_path, "inference", "subject", f"{modality}.nii.gz")
        cmd_cp_file = f'ln -sfn {os.path.abspath(in_path)} {out_path}'
        os.system(cmd_cp_file)
    os.system(f'ln -sfn {os.path.abspath(pred_img)} {os.path.join(tmp_path, "inference", "subject", f"{target_modality}.nii.gz")}')
    data_path = os.path.join(tmp_path, 'inference')
    out_path = os.path.join(tmp_path, 'inference')
    cmd_fets = f'PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python {fets_root}/usr/bin/OpenFederatedLearning/venv/bin/python {fets_root}/usr/bin/OpenFederatedLearning/submodules/fets_ai/Algorithms/fets/bin/brainmage_validation_scores_to_disk.py --data_path {data_path} --output_pardir {out_path} --process_training_data'
    os.system(cmd_fets)
    return os.path.join(tmp_path, 'inference.nii.gz')

def main():
    config = default_argument_parser()
    logger = get_logger('Config')
    logger.info(config)

    test_loaders = get_test_loaders(config)
    model = create_model(config)
    model.isTrain = False
    model.setup(config)
    out_path = os.path.join(config.checkpoints_dir, config.name, 'evaluate')
    os.makedirs(out_path, exist_ok=True)
    fw = open(os.path.join(out_path, 'evaluate.txt'), 'a')
    predictor = _get_predictor(model, out_path, config)

    ori_path = config.loaders.test.ori_file_path
    prefix_img = '_predictions0.nii.gz'
    prefix_ori = '_ori.nii.gz'
    prefix_input = '_predictions2.nii.gz'
    c_psnr = []
    c_ssim = []
    c_psnr_slice = []
    c_ssim_silce = []
    c_dice = []
    for test_loader in test_loaders:
        
        # run the model prediction on the test_loader and save the results in the output_dir
        subject = test_loader.dataset.file_path.split('/')[-1].split('.')[0]
        # if os.path.exists(os.path.join(out_path, subject + prefix_ori)): continue
        
        with torch.no_grad():
            predictor(test_loader)
        
        torch.cuda.empty_cache()
        
        input = nib.load(os.path.join(out_path, subject+prefix_input))
        img = nib.load(os.path.join(out_path, subject+prefix_img))

        target_modality = test_loader.dataset.output_modality
        target_img = nib.load(glob.glob(os.path.join(ori_path, subject, subject+f'*{target_modality}.nii.gz'))[0])
        img_data = img.get_fdata().transpose(2, 1, 0)
        target_data = target_img.get_fdata().transpose(2, 1, 0)
        input_data = input.get_fdata().transpose(2, 1, 0)
        # target_data = __percentile_clip(target_data)
        # img_data = __percentile_clip(img_data + 1)
        target_data = target_data / 255.0
        img_data = (img_data + 1) / 2
        target_data = np.clip(target_data, 0, 1)
        img_data = np.clip(img_data, 0, 1)

        print(img_data.shape, target_data.shape)

        if eval_dice:
            # img_data = np.clip(img.get_fdata().transpose(2, 1, 0), -1, 1)
            out_img = nib.Nifti1Image(img_data.transpose(2, 1, 0), affine=target_img.affine, header=target_img.header)
            nib.save(out_img, os.path.join(out_path, subject+prefix_img))
            label = fets_infer(ori_path, subject, target_modality, os.path.join(out_path, subject+prefix_img))
            label = nib.load(label)
            label = np.round(label.get_fdata()).astype('uint8')
            '''
            target_label = nib.load(glob.glob(os.path.join(ori_path, subject, subject + f'*seg.nii.gz'))[0])
            target_label = target_label.get_fdata()
            target_label[target_label==4] = 3
            label[label==4] = 3
            dice_1, dice_2, dice_3, dice = dice_brats(label, target_label)
            '''
            dice = 0.0
            label = nib.Nifti1Image(label, affine=target_img.affine, header=target_img.header)
            prefix_label = '_predictions1.nii.gz'
            nib.save(label, os.path.join(out_path, subject + prefix_label))
        else:
            dice = 0.0

        oneBEva = evaluate_3D(img_data, target_data, data_range=None)
        oneBEva_slice = evaluate_slice(img_data, target_data, data_range=None)

        c_psnr.append(oneBEva[0])
        c_ssim.append(oneBEva[1])
        c_psnr_slice.append(oneBEva_slice[0])
        c_ssim_silce.append(oneBEva_slice[1])
        c_dice.append(dice)
        img = nib.Nifti1Image(input_data.transpose(2, 1, 0), affine=target_img.affine, header=target_img.header)
        nib.save(img, os.path.join(out_path, subject + prefix_input))
        img = nib.Nifti1Image(img_data.transpose(2, 1, 0), affine=target_img.affine, header=target_img.header)
        nib.save(img, os.path.join(out_path, subject+prefix_img))
        img = nib.Nifti1Image(target_data.transpose(2, 1, 0), affine=target_img.affine, header=target_img.header)
        nib.save(img, os.path.join(out_path, subject + prefix_ori))
        metrics = " subject:{}   psnr:{:.6}, ssim:{:.6}, psnr_slice:{:.6}, ssim_slice:{:.6}, dice:{:.6}\n".format(subject, oneBEva[0], oneBEva[1], oneBEva_slice[0], oneBEva_slice[1], dice)
        fw.write(metrics)
        print(metrics)
        

    metrics = " ^^^VALIDATION mean psnr:{:.6}, ssim:{:.6}, psnr_slice:{:.6}, ssim_slice:{:.6}, dice:{:.6}\n".format(np.mean(c_psnr), np.mean(c_ssim), np.mean(c_psnr_slice), np.mean(c_ssim_silce), np.mean(c_dice))
    metrics += " std   psnr:{:.6}, ssim:{:.6}, psnr_slice:{:.6}, ssim_slice:{:.6}, dice:{:.6}\n".format(np.std(c_psnr), np.std(c_ssim), np.std(c_psnr_slice), np.std(c_ssim_silce), np.std(c_dice))
    fw.write(metrics)
    print(metrics)
    


if __name__ == '__main__':
    main()

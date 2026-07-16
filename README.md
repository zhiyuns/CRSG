## CRSG: Enhancing Generative Models for Modality Imputation of 3-D MRIs via Consistency-Aware Refinement and Super-Resolution Guidance

**Official PyTroch implementation of the *TNNLS 2026* paper**<br></sub>

<div align="center">
  <img src="./docs/overall.png" width="100%"/>
</div>

**Enhancing Generative Models for Modality Imputation of 3-D MRIs via Consistency-Aware Refinement and Super-Resolution Guidance**<br>
Zhiyun Song, Xin Wang, Honglin Xiong, Mengjun Liu, Manman Fei, Xiangyu Zhao, Zhenrong Shen, Sheng Wang, Dongdong Chen, Linlin Yao, Qian Wang, Lichi Zhang<br>

Abstract: *Reconstructing missing modalities of magnetic resonance images (MRIs) is a significant challenge in the medical imaging field. Current generative approaches such as generative adversarial networks (GANs) and diffusion models (DMs) have shown promise in synthesizing high-fidelity 2-D slices. However, they fall short in producing high-quality 3-D results due to their inability to leverage the contextual information across adjacent slices, resulting in low-quality images with poor interplane consistency. This problem is exacerbated when trained on datasets obtained with 2-D scanning protocols, where different MRI modalities have varying resolution between slices, leading to blurry and low-resolution results. 
To overcome these issues, we propose a novel fine-tuning strategy that can enhance the 2-D multimodal synthesis models to improve both consistency and interplane resolution in 3-D images. We begin by developing a novel attention-based module that can effectively empower generative models to produce 3-D results with high consistency between adjacent slices. Furthermore, we incorporate self-supervised super-resolution (SR) to deal with the varying resolution problem and eventually improve the interplane resolution of generated images. Instead of directly applying SR models that may bring about potential artifacts, we design a novel uncertainty modulation strategy, which optimizes the utilization of super-resolved
images for high-quality reconstruction. We extensively evaluate our method through supervised and unsupervised multimodal synthesis using different generative models, including GAN- and DM-based models, all of which demonstrate the superiority and flexibility of the proposed method.*

## Release notes

This repository is built upon [CycleGAN and pix2pix in PyTorch](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) and our previous work [AFCM](https://github.com/zhiyuns/AFCM).

## Requirements

* We recommend Linux for performance and compatibility reasons.
* 1 high-end NVIDIA GPUs with at least 24 GB of memory.
* CUDA toolkit 10.2 or later.  Use at least version 11.1 if running on RTX 3090.  (Why is a separate CUDA toolkit installation required?  See comments in [#2](https://github.com/NVlabs/stylegan2-ada-pytorch/issues/2#issuecomment-779457121).)
* 64-bit Python 3.8 and PyTorch 1.9.1. See [https://pytorch.org/](https://pytorch.org/) for PyTorch install instructions. One way to install Pytorch 1.9.1, which has been verify by the author, is:
`pip install torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 -f https://download.pytorch.org/whl/torch_stable.html`
*  Other dependencies: `pip install -r requirements.txt`

## Preparing datasets

Please make sure that the MR images of a subject have the same shape, which means you should pre-resample the LR image using nearest intepolation. The first slice of the MR images should be strictly aligned.

The datasets for training should be reformatted as the h5py file. Please refer to `./data/prepare_h5.py` for preparing the dataset.

Then, you need to split the dataset into training/validation/testing by putting them in the corresponding subdirs.

## Getting started
Prepare the [SAM repo](https://github.com/facebookresearch/segment-anything) and the ViT-B checkpoint:
```.bash
cd ..
git clone https://github.com/facebookresearch/segment-anything.git
cd segment-anything
mkdir checkpoints
cd checkpoints
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
```

For GAN-based modality imputation, we first train the 2D-based generation model with
```.bash
python train.py --config-file ./configs/brasyn/crsg/translation.yml --model comodgan
```
Then the 3D-based adaptation is trained with
```.bash
python train.py --config-file ./configs/brasyn/crsg/translation_3D_adaptation.yml --model comodgan3d
```

Once finishing training, you may get the results and the evaluation metrics by running
```.bash
python evaluate.py --config-file same/with/training.yml epoch latest
```
Our checkpoint is also available at [checkpoints](https://huggingface.co/Astrostellar/CRSG), feel free to place it into correct directory and evaluate the results

## Citation

```bibtex
@ARTICLE{CRSG2026,
  author={Song, Zhiyun and Wang, Xin and Xiong, Honglin and Liu, Mengjun and Fei, Manman and Zhao, Xiangyu and Shen, Zhenrong and Wang, Sheng and Chen, Dongdong and Yao, Linlin and Wang, Qian and Zhang, Lichi},
  journal={IEEE Transactions on Neural Networks and Learning Systems}, 
  title={Enhancing Generative Models for Modality Imputation of 3-D MRIs via Consistency-Aware Refinement and Super-Resolution Guidance}, 
  year={2026},
  volume={},
  number={},
  pages={1-15}
}
```

## Development

This is a research reference implementation and is treated as a one-time code drop. As such, we do not accept outside code contributions in the form of pull requests.


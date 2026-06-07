import glob
import os
import torch
import random
from itertools import chain
import h5py
import numpy as np
from .augment import transforms
from .utils import get_slice_builder, ConfigDataset, calculate_stats
from .get_util import get_logger
from torch.utils.data import ConcatDataset
logger = get_logger('TrainingSetup')

GLOBAL_RANDOM_STATE = np.random.RandomState(50)

def get_cls_label(shape, idx):
    onehot = np.zeros(shape, dtype=np.float32)
    onehot[idx] = 1
    label = onehot
    return label.copy()

def determine_target_modality(raw_keys, out_keys):
    target_modality = []
    for key in out_keys:
        if key in raw_keys:
            continue
        else:
            target_modality.append(key)
    if len(target_modality) == 0:
        return None
    elif len(target_modality) == 1:
        return target_modality[0]
    else:
        assert False, 'multiple target modalities found'

class AbstractHDF5Dataset(ConfigDataset):
    """
    Implementation of torch.utils.data.Dataset backed by the HDF5 files, which iterates over the raw and label datasets
    patch by patch with a given stride.
    """

    def __init__(self, file_path,
                 phase,
                 slice_builder_config,
                 transformer_config,
                 raw_internal_path_in=('raw'),
                 raw_internal_path_out=('raw'),
                 rand_output=False,
                 cat_inputs=False,
                 thickness=(),
                 slice_num=4,
                 slice_num_out=1,
                 mirror_padding=(0, 0, 0),
                 test_output_modality=None,
                 global_normalization=True,
                 sr_guided=False,):
        """
        :param file_path: path to H5 file containing raw data as well as labels and per pixel weights (optional)
        :param phase: 'train' for training, 'val' for validation, 'test' for testing; data augmentation is performed
            only during the 'train' phase
        :para'/home/adrian/workspace/ilastik-datasets/VolkerDeconv/train'm slice_builder_config: configuration of the SliceBuilder
        :param transformer_config: data augmentation configuration
        :param raw_internal_path_in (list): input H5 internal path to the raw dataset
        :param raw_internal_path_out (list): output H5 internal path to the raw dataset
        :param rand_output (bool): whether randomly select the output modality
        :param cat_inputs (bool): whether concatenate the input modalities
        :param thickness (list): the thickness of the input
        :param slice_num (int): the number of slices to use
        :param slice_num_out (int): the number of output slices to use
        :param global_normalization (bool): whether use global normalization
        """
        assert phase in ['train', 'val', 'test']
        self.cat_inputs = cat_inputs
        self.phase = phase
        self.file_path = file_path
        self.raw_internal_path_in = raw_internal_path_in
        self.raw_internal_path_out = raw_internal_path_out
        self.rand_output = rand_output
        raw_internal_path = list(set(self.raw_internal_path_in + self.raw_internal_path_out))
        if sr_guided:
            raw_internal_path += [each_path+'_grl' for each_path in raw_internal_path]
        self.thickness = thickness
        self.slice_num = slice_num
        self.slice_num_out = slice_num_out
        self.sr_guided = sr_guided

        input_file = self.create_h5_file(file_path)

        self.raw = self.fetch_and_check(input_file, raw_internal_path)

        if global_normalization:
            stats = calculate_stats(self.raw)
        else:
            stats = {'pmin': None, 'pmax': None, 'mean': None, 'std': None}

        # normalize the shape to (256, 256)
        self.mirror_padding = mirror_padding
        if self.phase == 'test':
            crop_transform = transforms.CropToFixed(None, slice_builder_config.patch_shape[1:], True, 'constant')
            for key in self.raw.keys():
                self.raw[key] = crop_transform(self.raw[key])
        
        self.transformer = transforms.Transformer(transformer_config, stats)
        if self.phase == 'test':
            example_raw = list(self.raw.values())[0]
            slice_builder = get_slice_builder(example_raw, None,
                                            None, slice_builder_config)
            self.shape = example_raw.shape
        else:
            example_raw = self.raw[self.raw_internal_path_in[0]]
            slice_builder = get_slice_builder(example_raw, None,
                                            None, slice_builder_config)
            self.shape = example_raw.shape

        self.raw_slices = slice_builder.raw_slices
        if self.phase == 'test':
            if test_output_modality is None:
                self.output_modality = determine_target_modality(self.raw.keys(), self.raw_internal_path_out)
            else:
                self.output_modality = test_output_modality

        self.patch_count = len(self.raw_slices)
        logger.info(f'Number of patches: {self.patch_count}')
    
    @staticmethod
    def fetch_and_check(input_file, internal_paths):
        ds_dict = {}
        shape = None
        for each_path in internal_paths:
            # if each_path not in input_file.keys():
            #     print(f'Image {each_path} not found!')
            #     continue
            try:
                ds = input_file[each_path]
            except KeyError:
                print(f'Image {each_path} not found!')
                continue
            if ds.ndim == 2:
                # expand dims if 2d
                ds = np.expand_dims(ds, axis=0)
            ds_dict[each_path] = ds
            if shape is None:
                shape = ds.shape
            else:
                assert shape == ds.shape, 'All datasets have to be of the same shape'
        return ds_dict

    def __getitem__(self, idx):
        if idx >= len(self):
            raise StopIteration

        # determine the thickness
        if len(self.thickness)>0:
            if self.phase == 'train':
                thickness = random.choice(self.thickness)
            else:
                thickness = self.thickness[0]
        else:
            thickness = -1

        # determine the output modality
        if self.phase == 'train' and self.rand_output:
            modality_B = random.choice(self.raw_internal_path_out)
        elif self.phase == 'test':
            modality_B = self.output_modality if self.output_modality is not None else self.raw_internal_path_out[-1]
        else:
            modality_B = self.raw_internal_path_out[-1]
        if self.cat_inputs:
            modality_As = self.raw_internal_path_in.copy()
            modality_As[modality_As.index(modality_B)] = None
        else:
            modality_As = [self.raw_internal_path_in[0]]
        
        # get the slice for a given index 'idx'
        raw_idx = self.raw_slices[idx]
        data_dict = {}
        raw_transform = self.transformer.raw_transform()
        data_A = []
        empty_tensor = raw_transform(np.zeros((1, self.shape[-2], self.shape[-1])))
        for modality_A in modality_As:
            if self.slice_num == 1:
                idx_A = idx
                if modality_A is not None:
                    data_A.append(raw_transform(self.raw[modality_A][raw_idx]))
                else:
                    data_A.append(empty_tensor)
            else:
                idx_A = int((idx // thickness) * thickness)
                raw_idx_As = []
                for posi_idx in range(self.slice_num):
                    posi = idx_A + thickness * (posi_idx + 1 - (self.slice_num + 1) // 2)
                    if posi < 0 or posi > self.patch_count - 1:
                        raw_idx_As.append(None)
                    else:
                        raw_idx_As.append(self.raw_slices[posi])
                '''
                raw_idx_A_minus = self.raw_slices[idx_A - thickness] if idx_A - thickness >= 0 else None
                raw_idx_A = self.raw_slices[idx_A]
                raw_idx_A_plus = self.raw_slices[idx_A + thickness] if idx_A + thickness <= self.patch_count - 1 else None
                raw_idx_A_plus_plus = self.raw_slices[idx_A + thickness * 2] if idx_A + thickness * 2 <= self.patch_count - 1 else None
                raw_idx_As = [raw_idx_A_minus, raw_idx_A, raw_idx_A_plus, raw_idx_A_plus_plus]
                '''
                for slice_idx in raw_idx_As:
                    if slice_idx is not None and modality_A is not None:
                        raw_transform = self.transformer.raw_transform()
                        data_A.append(raw_transform(self.raw[modality_A][slice_idx]))
                    else:
                        data_A.append(empty_tensor)
        data_dict['A'] = torch.cat(data_A)
        if self.phase != 'test':
            raw_transform = self.transformer.raw_transform()
            data_B = []
            data_B_sr = []
            if self.slice_num_out == 1:
                data_B.append(raw_transform(self.raw[modality_B][self.raw_slices[idx]]))
            else:
                idx_B = int((idx // thickness) * thickness)
                # for posi_idx in range(self.slice_num):
                #     posi = idx_B + thickness * (posi_idx + 1 - (self.slice_num + 1) // 2)
                #     if posi < 0 or posi > self.patch_count - 1:
                #         raw_idx_As.append(None)
                #     else:
                #         raw_idx_As.append(self.raw_slices[posi])

                raw_idx_Bs = []
                for posi_idx in range(self.slice_num):
                    posi = idx_B + thickness * (posi_idx + 1 - (self.slice_num + 1) // 2)
                    if posi < 0 or posi > self.patch_count - 1:
                        raw_idx_Bs.append(None)
                    else:
                        raw_idx_Bs.append(self.raw_slices[posi])
                '''
                raw_idx_B_minus = self.raw_slices[idx_B - thickness] if idx_B - thickness >= 0 else None
                raw_idx_B = self.raw_slices[idx_B]
                raw_idx_B_plus = self.raw_slices[idx_B + thickness] if idx_B + thickness <= self.patch_count - 1 else None
                raw_idx_B_plus_plus = self.raw_slices[idx_B + thickness * 2] if idx_B + thickness * 2 <= self.patch_count - 1 else None
                raw_idx_Bs = [raw_idx_B_minus, raw_idx_B, raw_idx_B_plus, raw_idx_B_plus_plus]
                '''
                for slice_idx in raw_idx_Bs:
                    if slice_idx is not None:
                        data_B.append(raw_transform(self.raw[modality_B][slice_idx]))
                        if self.sr_guided and self.phase == 'train':
                            data_B_sr.append(raw_transform(self.raw[modality_B+'_grl'][slice_idx]))
                    else:
                        data_B.append(empty_tensor)
                        if self.sr_guided and self.phase == 'train':
                            data_B_sr.append(empty_tensor)
            data_dict['B'] = torch.cat(data_B)
            if self.sr_guided and self.phase == 'train':
                data_dict['B_sr'] = torch.cat(data_B_sr)
            data_dict['B_class'] = get_cls_label(len(self.raw_internal_path_out), self.raw_internal_path_out.index(modality_B))
            data_dict['B_idx'] = torch.Tensor([idx])
            data_dict['slice_idx'] = np.array([idx - idx_A], dtype=np.float32) / thickness
            return data_dict
        else:
            B_class = get_cls_label(len(self.raw_internal_path_out), self.raw_internal_path_out.index(modality_B))
            return data_dict['A'], torch.Tensor(B_class), raw_idx    
        
    def __len__(self):
        return self.patch_count

    @staticmethod
    def create_h5_file(file_path):
        raise NotImplementedError

    @staticmethod
    def _check_volume_sizes(raw, label):
        def _volume_shape(volume):
            if volume.ndim == 3:
                return volume.shape
            return volume.shape[1:]

        for each_raw in raw.values():
            for each_label in label.values():
                assert each_raw.ndim in [3, 4], 'Raw dataset must be 3D (DxHxW) or 4D (CxDxHxW)'
                assert each_label.ndim in [3, 4], 'Label dataset must be 3D (DxHxW) or 4D (CxDxHxW)'
                assert _volume_shape(each_raw) == _volume_shape(each_label), 'Raw and labels have to be of the same size'

    @classmethod
    def create_datasets(cls, dataset_config, phase):
        phase_config = dataset_config['train'] if phase == 'train' else dataset_config['test']

        # load data augmentation configuration
        transformer_config = phase_config['transformer']
        # load slice builder config
        slice_builder_config = phase_config['slice_builder']
        # load files to process
        file_paths = phase_config['file_paths']
        # file_paths may contain both files and directories; if the file_path is a directory all H5 files inside
        # are going to be included in the final file_paths
        file_paths = cls.traverse_h5_paths(file_paths)

        datasets = []
        for file_path in file_paths:
            try:
                logger.info(f'Loading {phase} set from: {file_path}...')
                dataset = cls(file_path=file_path,
                              phase=phase,
                              slice_builder_config=slice_builder_config,
                              transformer_config=transformer_config,
                              raw_internal_path_in=dataset_config.get('raw_internal_path_in', 'raw'),
                              raw_internal_path_out=dataset_config.get('raw_internal_path_out', 'raw'),
                              rand_output=dataset_config.get('rand_output', False),
                              cat_inputs=dataset_config.get('cat_inputs', False),
                              mirror_padding=dataset_config.get('mirror_padding', (0, 0, 0)),
                              thickness=dataset_config.get('thickness', ()),
                              slice_num=dataset_config.get('slice_num', 4),
                              slice_num_out=dataset_config.get('slice_num_out', 1),
                              test_output_modality=dataset_config.get('test_output_modality', None),
                              global_normalization=dataset_config.get('global_normalization', None),
                              sr_guided=dataset_config.get('sr_guided', False),)
                datasets.append(dataset)
            except Exception:
                logger.error(f'Skipping {phase} set: {file_path}', exc_info=True)
        return datasets

    @staticmethod
    def traverse_h5_paths(file_paths):
        assert isinstance(file_paths, list)
        results = []
        for file_path in file_paths:
            if os.path.isdir(file_path):
                # if file path is a directory take all H5 files in that directory
                iters = [glob.glob(os.path.join(file_path, ext)) for ext in ['*.h5', '*.hdf', '*.hdf5', '*.hd5']]
                for fp in chain(*iters):
                    results.append(fp)
            else:
                results.append(file_path)
        return results


class StandardHDF5Dataset(AbstractHDF5Dataset):
    """
    Implementation of the HDF5 dataset which loads the data from all of the H5 files into the memory.
    Fast but might consume a lot of memory.
    """

    def __init__(self, file_path, phase, slice_builder_config, transformer_config, 
                 raw_internal_path_in='raw', raw_internal_path_out='raw', rand_output=False, cat_inputs=False, mirror_padding=(0,0,0),
                 thickness=(), slice_num=3, slice_num_out=1, test_output_modality=None, global_normalization=True, sr_guided=False):
        super().__init__(file_path=file_path,
                         phase=phase,
                         slice_builder_config=slice_builder_config,
                         transformer_config=transformer_config,
                         raw_internal_path_in=raw_internal_path_in,
                         raw_internal_path_out=raw_internal_path_out,
                         rand_output=rand_output,
                         cat_inputs=cat_inputs,
                         mirror_padding=mirror_padding,
                         thickness=thickness,
                         slice_num=slice_num,
                         slice_num_out=slice_num_out,
                         test_output_modality=test_output_modality,
                         global_normalization=global_normalization,
                         sr_guided=sr_guided)

    @staticmethod
    def create_h5_file(file_path):
        return h5py.File(file_path, 'r')

class LazyHDF5Dataset(AbstractHDF5Dataset):
    """
    Implementation of the HDF5 dataset which loads the data from all of the H5 files into the memory.
    Fast but might consume a lot of memory.
    """

    def __init__(self, file_path, phase, slice_builder_config, transformer_config, 
                 raw_internal_path_in='raw', raw_internal_path_out='raw', rand_output=False, cat_inputs=False, mirror_padding=(0,0,0),
                 thickness=(), slice_num=3, slice_num_out=1, test_output_modality=None, global_normalization=True, sr_guided=False):
        super().__init__(file_path=file_path,
                         phase=phase,
                         slice_builder_config=slice_builder_config,
                         transformer_config=transformer_config,
                         raw_internal_path_in=raw_internal_path_in,
                         raw_internal_path_out=raw_internal_path_out,
                         rand_output=rand_output,
                         cat_inputs=cat_inputs,
                         mirror_padding=mirror_padding,
                         thickness=thickness,
                         slice_num=slice_num,
                         slice_num_out=slice_num_out,
                         test_output_modality=test_output_modality,
                         global_normalization=global_normalization,
                         sr_guided=sr_guided)

    @staticmethod
    def create_h5_file(file_path):
        return LazyHDF5File(file_path)

class LazyHDF5File:
    """Implementation of the LazyHDF5File class for the LazyHDF5Dataset."""

    def __init__(self, path, internal_path=None):
        self.path = path
        self.internal_path = internal_path
        if self.internal_path:
            with h5py.File(self.path, "r") as f:
                self.ndim = f[self.internal_path].ndim
                self.shape = f[self.internal_path].shape
    
    def ravel(self):
        with h5py.File(self.path, "r") as f:
            data = f[self.internal_path][:].ravel()
        return data

    def __getitem__(self, arg):
        if isinstance(arg, str) and not self.internal_path:
            return LazyHDF5File(self.path, arg)

        if arg == Ellipsis:
            return LazyHDF5File(self.path, self.internal_path)

        with h5py.File(self.path, "r") as f:
            data = f[self.internal_path][arg]

        return data


class CmsrDataset(ConcatDataset):
    def __init__(self, opt, phase='train'):
        train_datasets = StandardHDF5Dataset.create_datasets(opt, phase=phase)
        super(CmsrDataset, self).__init__(train_datasets)

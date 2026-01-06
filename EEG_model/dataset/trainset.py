
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np


class trainDataset(Dataset):
    def __init__(self, dataset_name="CHB", n=[], ite=1, augmentation=1, using_ictal=1,
                 scaler=0, patient_id=None, patient_name=None, ch_num=1, target_preictal_interval=15, step_preictal=5):
        data, label = [], []
        self.scaler = scaler  # whether to balance preictal data and interictal data
        self.augmentation = augmentation  # whether using data augmentation
        self.using_ictal = using_ictal  # whether using ictal data
        self.data_path = 'data_path'  # placeholder path
        self.patient_id = patient_id  # patient id
        self.patient_name = patient_name  # patient name
        self.ch_num = ch_num  # number of channels
        self.target_preictal_interval = target_preictal_interval  # how long we decide as preictal. Default set to 15 min
        self.step_preictal = step_preictal  # step of sliding window

        # Random data generation for testing
        for i in range(3):  # assuming 3 seizures for the sake of example
            samples_preictal = 180
            samples_ictal = 38
            samples_interictal = 300
            length = 1280
            channels = 19

            preIctal = np.random.randn(samples_preictal, channels, length)
            interIctal = np.random.randn(samples_interictal, channels, length)
            Ictal = np.random.randn(samples_ictal, channels, length)

            if (len(preIctal.shape) == 3):
                preIctal = preIctal.transpose(0, 2, 1)
                Ictal = Ictal.transpose(0, 2, 1)
                interIctal = interIctal.transpose(0, 2, 1)

            if self.using_ictal == 1:
                print("using ictal data")
                preIctal = np.concatenate((preIctal, Ictal), 0)

            if self.augmentation == 1:
                print("doing augmentation")
                temp = []
                indT = np.arange(len(preIctal) * 2)
                for _ in range(ite):
                    tmp = np.concatenate(np.split(preIctal, 2, -1), 0)
                    np.random.shuffle(indT)
                    tmp = tmp[indT]
                    tmp = np.concatenate(np.split(tmp, 2, 0), -1)
                    temp.append(tmp)
                temp.append(preIctal)
                temp = np.concatenate(temp, 0)
                preIctal = temp

            data.append(preIctal)

            ind = np.arange(0, len(interIctal))
            np.random.shuffle(ind)
            if self.scaler == 1:
                data.append(interIctal[ind[:int(self.scaler * len(preIctal))], :, :])
                label.append(np.ones((preIctal.shape[0], 1)))
                label.append(np.zeros((int(self.scaler * len(preIctal)), 1)))
            else:
                data.append(interIctal)
                label.append(np.ones((preIctal.shape[0], 1)))
                label.append(np.zeros((interIctal.shape[0], 1)))
            print('seizure {} : preictal {} | Ictal {} | interIctal {}'.format(i, preIctal.shape, Ictal.shape,
                                                                               interIctal.shape))

        data, label = np.array(data), np.array(label)
        data, label = np.concatenate(data, 0), np.concatenate(label, 0)
        if (len(preIctal.shape) == 3):
            data = data[:, np.newaxis, :, :].astype('float32')
        label = label.astype('int64')
        self.x_data = torch.from_numpy(data)
        self.y_data = torch.from_numpy(label)
        self.len = data.shape[0]
        print("Target {} Dataset : {} {}".format(str(augmentation), self.x_data.shape, self.y_data.shape))
        print("preIctal {} | interIctal {}\n".format(sum(np.array(label) == 1), sum(np.array(label) == 0)))

    def __getitem__(self, index):
        return self.x_data[index], self.y_data[index]

    def __len__(self):
        return self.len


# Testing the data loader
if __name__ == "__main__":
    dataset = trainDataset()
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)

    for i, (inputs, labels) in enumerate(dataloader):
        print(f"Batch {i + 1}:")
        print(f"Input shape: {inputs.shape}")
        print(f"Label shape: {labels.shape}")
        if i == 2:  # only check first 3 batches
            break

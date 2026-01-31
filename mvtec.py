import os
import torch
from torchvision import transforms
from PIL import Image

ClassName = [
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
]

class MVTecDataset(torch.utils.data.Dataset):
    def __init__(
            self,
            root,
            classname,
            image_size=224,
            mode="train",
    ):
        super(MVTecDataset, self).__init__()

        self.root = root
        self.image_size = image_size
        self.mode = mode
        self.classname = classname

        self.image_path, self.mask_path = self.get_data_to_use()

        self.transforms = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])

        self.transforms_mask = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.image_path)

    def __getitem__(self, idx):
        image = Image.open(self.image_path[idx]).convert("RGB")
        image = self.transforms(image)

        if self.mode == "test" and self.mask_path[idx] is not None:
            mask = Image.open(self.mask_path[idx]).convert("L")
            mask = self.transforms_mask(mask)
        else:
            mask = torch.zeros([1, *image.size()[1:]])

        return {
            "image": image,
            "mask": mask,
            "image_path": self.image_path[idx],
        }

    def get_data_to_use(self):
        image_to_iter=[]
        mask_to_iter=[]

        base_path = os.path.join(self.root, self.classname)

        if self.mode == "train":
            img_dir = os.path.join(base_path, "train", "good")
            for img in sorted(os.listdir(img_dir)):
                image_to_iter.append(os.path.join(img_dir, img))
                mask_to_iter.append(None)

        else:  # test
            test_dir = os.path.join(base_path, "test")
            for defect in sorted(os.listdir(test_dir)):
                defect_dir = os.path.join(test_dir, defect)
                for img in sorted(os.listdir(defect_dir)):
                    img_path = os.path.join(defect_dir, img)
                    image_to_iter.append(img_path)

                    if defect == "good":
                        mask_to_iter.append(None)
                    else:
                        mask_name = img.replace(".png", "_mask.png")
                        mask_path = os.path.join(
                            base_path,
                            "ground_truth",
                            defect,
                            mask_name
                        )
                        mask_to_iter.append(mask_path)

        return image_to_iter, mask_to_iter


if __name__ == "__main__":
    train_dataset = MVTecDataset("F:\mvtec_anomaly_detection", "bottle", image_size=224, mode="train")
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=1)


    test_dataset = MVTecDataset("F:\mvtec_anomaly_detection", "bottle", image_size=224, mode="test")
    test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=1)
    print(len(test_dataset))



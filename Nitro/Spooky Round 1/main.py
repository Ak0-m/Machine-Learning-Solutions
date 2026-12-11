#!/usr/bin/env python
# coding: utf-8

# In[1]:


from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import v2
from torchvision.ops import generalized_box_iou_loss
from torch import nn
import torch
from functools import partial

import pandas as pd
from PIL import Image
import csv

import os


# In[2]:


device = "cuda"


# In[3]:


os.listdir(path="./images/inference/")[0].split(".")[0]


# In[4]:


idx = pd.read_csv("./train_data.csv")
idx = idx[idx["label"] == 1]["image_id"].index


# In[5]:


df = pd.read_csv("./train_data.csv")

for i in os.listdir(path="./images/inference/"):
    im = Image.open(f"./images/inference/{i}")


# In[6]:


class TrainData(Dataset):
    def __init__(self, csv_path, img_path):
        self.img_path = img_path
        self.df = pd.read_csv(csv_path)

        self.tf = v2.Compose([v2.ToImage(), v2.Resize((256, 256)), v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        im = self.df["image_id"][idx]
        im = self.tf(Image.open(f"{self.img_path}{im}.jpg"))
        targetC = self.df["label"][idx]
        targetR = torch.tensor([self.df["bbox_xmin"][idx], self.df["bbox_ymin"][idx], self.df["bbox_xmax"][idx], self.df["bbox_ymax"][idx]])
        targetR /= 512

        return im, targetC, targetR


# In[7]:


class model1(nn.Module):
    def __init__(self):
        super().__init__()
        self.con1 = nn.Conv2d(3, 32, 2, padding=1)
        self.con2 = nn.Conv2d(32, 64, 2, padding=1)
        self.con3 = nn.Conv2d(64, 128, 2, padding=1)
        self.con4 = nn.Conv2d(128, 256, 2, padding=1)

        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout(0.25)

        self.fc1 = nn.Linear(65536, 512)
        self.fc2 = nn.Linear(512, 1)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.con1(x))))
        x = self.pool(torch.relu(self.bn2(self.con2(x))))
        x = self.pool(torch.relu(self.bn3(self.con3(x))))
        x = self.pool(torch.relu(self.bn4(self.con4(x))))

        x = self.drop(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x)) 
        x = self.fc2(x)

        return x


# In[8]:


class model2(nn.Module):
    def __init__(self):
        super().__init__()
        self.con1 = nn.Conv2d(3, 32, 2, padding=1)
        self.con2 = nn.Conv2d(32, 64, 2, padding=1)
        self.con3 = nn.Conv2d(64, 128, 2, padding=1)
        self.con4 = nn.Conv2d(128, 256, 2, padding=1)

        self.bn1 = nn.BatchNorm2d(32)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)

        self.pool = nn.MaxPool2d(2, 2)
        self.drop = nn.Dropout(0.25)

        self.fc1 = nn.Linear(65536, 512)
        self.fc2 = nn.Linear(512, 4)

    def forward(self, x):
        x = self.pool(torch.relu(self.bn1(self.con1(x))))
        x = self.pool(torch.relu(self.bn2(self.con2(x))))
        x = self.pool(torch.relu(self.bn3(self.con3(x))))
        x = self.pool(torch.relu(self.bn4(self.con4(x))))

        x = self.drop(x)
        x = torch.flatten(x, start_dim=1)
        x = torch.relu(self.fc1(x)) 
        x = self.fc2(x)

        xs, _ = torch.sort(x[:, [0, 2]], dim=1)
        ys, _ = torch.sort(x[:, [1, 3]], dim=1)

        return torch.stack([xs[:, 0], ys[:, 0], xs[:, 1], ys[:, 1]], dim=1)

        return x


# In[ ]:


dataset = TrainData("./train_data.csv", "./images/train/")
subset = Subset(dataset, idx)

datl1 = DataLoader(dataset, batch_size=16, shuffle=True)
datl2 = DataLoader(subset, batch_size=16, shuffle=True)

m1 = model1().to(device)
m2 = model2().to(device)

optim1 = torch.optim.Adam(m1.parameters(), lr = 0.00005)
optim2 = torch.optim.Adam(m2.parameters(), lr = 0.00001)

loss_fn1 = nn.BCEWithLogitsLoss()
loss_fn2 = loss_fn2 = partial(generalized_box_iou_loss, reduction="mean")

for epoch in range(50):
    epoch_l1 = 0.0
    epoch_l2 = 0.0

    for img, target, _ in datl1:
        img = img.to(device)
        target = target.to(device)

        optim1.zero_grad()
        preds = m1(img)
        loss = loss_fn1(preds.squeeze(-1), target.float())
        loss.backward()
        optim1.step()
        epoch_l1 += loss.item()

    for img, _, target, in datl2:
        img = img.to(device)
        target = target.to(device)

        optim2.zero_grad()
        preds = m2(img)
        loss = loss_fn2(preds, target.float())
        loss.backward()
        optim2.step()

        epoch_l2 += loss.item()
    print(epoch_l1 / len(datl1), epoch_l2 / len(datl2))


# In[ ]:


optim1 = torch.optim.Adam(m1.parameters(), lr = 0.000025)
optim2 = torch.optim.Adam(m2.parameters(), lr = 0.000025)

for epoch in range(20):
    epoch_l1 = 0.0
    epoch_l2 = 0.0

    for img, target, _ in datl1:
        img = img.to(device)
        target = target.to(device)

        optim1.zero_grad()
        preds = m1(img)
        loss = loss_fn1(preds.squeeze(-1), target.float())
        loss.backward()
        optim1.step()
        epoch_l1 += loss.item()

    for img, _, target, in datl2:
        img = img.to(device)
        target = target.to(device)

        optim2.zero_grad()
        preds = m2(img)
        loss = loss_fn2(preds, target.float())
        loss.backward()
        optim2.step()

        epoch_l2 += loss.item()
    print(epoch, epoch_l1 / len(datl1), epoch_l2 / len(datl2))


# In[51]:


torch.save(m1.state_dict(), "m1.pth")
torch.save(m2.state_dict(), "m2.pth")


# In[27]:


class TestDataset(Dataset):
    def __init__(self, img_path):
        self.img_path = img_path
        self.imgdir = os.listdir(path=img_path)

        self.tf = v2.Compose([v2.ToImage(), v2.Resize((256, 256)), v2.ToDtype(torch.float32, scale=True)])

    def __len__(self):
        return len(self.imgdir)

    def __getitem__(self, idx):
        im = self.tf(Image.open(f"{self.img_path}{self.imgdir[idx]}"))

        return im, self.imgdir[idx].split(".")[0]


# In[53]:


with open("output.csv", "w") as f:
    with torch.no_grad():
        m1.eval()
        m2.eval()
        wrt = csv.writer(f)
        wrt.writerow(["subtaskID", "datapointID", "answer"])
        test_data = TestDataset("./images/inference/")

        datlT = DataLoader(test_data, batch_size=16, shuffle=False)

        for img, ids in datlT:
            img = img.to(device)
            p1 = m1(img)
            p2 = m2(img)
            p1 = p1.to("cpu")
            p2 = p2.to("cpu")
            p1 = torch.sigmoid(p1) > 0.5
            for i in range(len(ids)):
                if p1[i] == 0:
                    cls = 0
                    cords = [-1, -1, -1, -1]
                else:
                    cls = 1
                    cords = [round(i*512,1) for i in p2[i].tolist()]
                wrt.writerow([1, ids[i], cls])
                wrt.writerow([2, ids[i], cords])


# In[ ]:





from typing import Union

import numpy as np
import pytorch_lightning as L
import torch
import torchmetrics

from utils.model import DINOv3SegNet, build_model

__all__ = ["SegModel", "DINOv3SegNet", "build_model"]


class SegModel(L.LightningModule):
    def __init__(self,model:torch.nn.Module,classes,lossfn:torch.nn.Module,lr=1e-4,lr_scheduler=None,ignore_index=None):
        super().__init__()
        self.network = model
        self.mode = 'multiclass' if classes >= 2 else 'binary'
        self.classes = classes
        self.lr = lr
        self.loss_func = lossfn
        self.lr_scheduler = lr_scheduler
        self.ignore_index = ignore_index
        self.save_hyperparameters(ignore=['model','lossfn','lr_scheduler'])
        self._setup_metrics(classes)
        self.steploss =[]
        self.trainloss = []
        self._train_loss_sum = None

    def _setup_metrics(self, classes):
        # ignore_index 让日志中的 mIOU 与损失口径一致（如 LoveDA 的 NoData=0）
        self.acc = torchmetrics.Accuracy(self.mode,num_classes=classes,average='macro',ignore_index=self.ignore_index)
        self.iou = torchmetrics.JaccardIndex(self.mode,num_classes=classes,average='macro',ignore_index=self.ignore_index)
        self.f1 = torchmetrics.F1Score(self.mode,num_classes=classes,average='macro',ignore_index=self.ignore_index)

    def forward(self,x):
        return self.network(x)

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        # 供 Trainer.predict 使用：numpy 无关的逐 batch 类别索引输出
        logits = self(batch["image"])
        if self.mode == "binary":
            pred = (torch.sigmoid(logits.squeeze(1)) > 0.5).long()
        else:
            pred = logits.argmax(dim=1)
        output = {"pred": pred}
        if "path" in batch:
            output["path"] = batch["path"]
        return output

    def share_step(self,batch, batch_idx,compute_metrics=False):
        image,mask = batch['image'],batch['mask']
        x_hat = self.forward(image)
        loss = self.loss_func(x_hat, mask)
        if compute_metrics:
            if self.mode == "binary":
                # torchmetrics 二分类指标按概率阈值判定，先把 logits 转成概率
                x_hat = torch.sigmoid(x_hat.squeeze(1))
            self.acc(x_hat,mask)
            self.iou(x_hat,mask)
            self.f1(x_hat,mask)
            self.steploss.append(loss.item())
        return loss

    def training_step(self, batch, batch_idx):
        loss = self.share_step(batch, batch_idx, compute_metrics=False)
        self.trainloss.append(loss.item())
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.share_step(batch,batch_idx,compute_metrics=True)
        return loss

    def on_train_epoch_end(self):
        self._train_loss_sum = np.mean(self.trainloss)


    def on_validation_epoch_end(self):
        if self._train_loss_sum is None:
            self._train_loss_sum = np.mean(self.steploss)
        self.log("TrainLoss", self._train_loss_sum)
        self.log("ValLoss", np.mean(self.steploss), prog_bar=True)
        self.log("Acc.", self.acc.compute())
        self.log("mIOU", self.iou.compute(), prog_bar=True)
        self.log("F1-Score", self.f1.compute())
        self.acc.reset()
        self.iou.reset()
        self.f1.reset()

    def on_fit_epoch_end(self):
        self.trainloss = []
        self.steploss = []

    def configure_optimizers(self):
        # 1. 定义优化器
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

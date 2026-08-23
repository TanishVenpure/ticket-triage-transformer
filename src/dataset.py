import torch
from torch.utils.data import Dataset


class TicketDataset(Dataset):
    def __init__(self, texts, category_labels, urgency_labels, tokenizer, max_length: int = 256):
        self.texts = list(texts)
        self.category_labels = list(category_labels)
        self.urgency_labels = list(urgency_labels)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "category_label": torch.tensor(self.category_labels[idx], dtype=torch.long),
            "urgency_label": torch.tensor(self.urgency_labels[idx], dtype=torch.long),
        }
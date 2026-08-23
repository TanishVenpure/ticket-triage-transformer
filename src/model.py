"""
Multi-task model: a shared transformer encoder with two classification heads
(category, urgency). Sharing the encoder lets the model learn representations
useful for both tasks, and is cheaper to train/serve than two separate models.
Works with any AutoModel-compatible encoder — set via BASE_MODEL in train.py.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class TicketClassifier(nn.Module):
    """
    Generic multi-task classifier — works with any AutoModel-compatible
    encoder (distilbert-base-uncased, bert-base-uncased, roberta-base, etc).
    Uses the first token of the last hidden state as the pooled representation,
    which is the correct [CLS]/<s> pooling convention across all of these.
    """

    def __init__(self, n_categories: int, n_urgency: int,
                 base_model_name: str,
                 dropout: float = 0.2):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size  # 768 for base-size models

        self.dropout = nn.Dropout(dropout)
        self.category_head = nn.Linear(hidden_size, n_categories)
        self.urgency_head = nn.Linear(hidden_size, n_urgency)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        first_token = outputs.last_hidden_state[:, 0]  # [CLS] or <s> token
        pooled = self.dropout(first_token)

        category_logits = self.category_head(pooled)
        urgency_logits = self.urgency_head(pooled)
        return category_logits, urgency_logits
"""
Helpers for the complaint text part of the project (notebook 03).

The CFPB stopped publishing complaint narratives in August 2026, so the text
comes from an archived copy on Hugging Face (davidheineman/consumer-finance-complaints-large),
which holds complaints up to January 2025. We join it to our own cleaned data
on complaint_id, so the labels still come from the CFPB database we downloaded.
"""

import os
import numpy as np
import pandas as pd
import torch

HF_DATASET = "hf://datasets/davidheineman/consumer-finance-complaints-large/"
TEXT_COLUMNS = ["complaint_id", "complaint_what_happened"]


def download_narratives(path, first_date="2020-01-01"):
    # reads the 11 parquet files from Hugging Face one at a time and keeps only the text we need
    # this needs internet access to huggingface.co (works in Colab)
    if os.path.exists(path):
        print("Narratives already saved at", path)
        return pd.read_parquet(path)
    pieces = []
    for i in range(11):
        file = HF_DATASET + "data/train-" + str(i).zfill(5) + "-of-00011.parquet"
        part = pd.read_parquet(file, columns=TEXT_COLUMNS + ["date_received"])
        part = part[part["date_received"] >= first_date]
        part = part[part["complaint_what_happened"].fillna("").str.strip() != ""]
        pieces.append(part[TEXT_COLUMNS])
        print("file", i, "kept", len(part), "complaints with text")
    narratives = pd.concat(pieces).drop_duplicates("complaint_id")
    narratives["complaint_id"] = narratives["complaint_id"].astype("int64")
    narratives.to_parquet(path, index=False)
    return narratives


def embed_texts(texts, tokenizer, model, max_length=128, batch_size=32):
    # turns each complaint into a 768 number vector with a pretrained BERT style model
    # we return two versions: the [CLS] token vector
    # and the average of all token vectors ignoring padding (called mean pooling)
    model.eval()
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(lengths)
    cls_vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    mean_vectors = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            # texts of similar length go in the same batch so there is less padding to process
            idx = order[start:start + batch_size]
            batch = [texts[i] for i in idx]
            enc = tokenizer(batch, truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1)
            mean = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            cls_vectors[idx] = hidden[:, 0].numpy()
            mean_vectors[idx] = mean.numpy()
            if start % (batch_size * 100) == 0:
                print(start, "of", len(texts), "done")
    return cls_vectors, mean_vectors

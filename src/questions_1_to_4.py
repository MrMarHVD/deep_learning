import numpy as py
import wget
import data_trf as data
import torch
import torch.nn as nn

def main():

    # Question 1
    # sliced_batch is here x_xtrain[0:32] e.g.
    def prepare_batch(sliced_batch, w2i):
        pad_idx = w2i[".pad"]
        
        # 1. Find the maximum length
        list_of_reviews = []
        for review in sliced_batch:
            list_of_reviews.append(len(review))
        max_length = max(list_of_reviews)

        # 2. Pad every review in sliced_batch to match max_length
        for review in sliced_batch:
            for _ in range(max_length - len(review)):
                review.append(pad_idx)

        # 3. Convert the padded sliced_batch to a tensor and return it
        batch = torch.tensor(sliced_batch, dtype=torch.long)
        

        
    # Question 2 and 3
    class BaselineModel(nn.Module):
        def __init__(self, vocab_size, numcls):
            super().__init__()
            
            self.embedding = nn.Embedding(vocab_size, 300)   
            self.linear = nn.Linear(300, numcls)

            def forward(self, x):
                # 1. Pass x through the embedding layer
                x = self.embedding(x)

                # 2. Global pooling
                x_meanp = x.mean(dim=1)
                x_maxp = x.max(dim=1)[0]
                x_selectp = x.select(dim=1, index=0)

                x = self.linear(x_maxp)
                return x

    # Question 4       
    class SelfAttentionModel(nn.Module):
        def __init__(self, vocab_size, numcls):
            super().__init__()

            self.embedding = nn.Embedding(vocab_size, 300)   
            self.linear = nn.Linear(300, numcls)

            def forward(self, x):
                # Embed the input sequence
                x = self.embedding(x)
                
                # Simple self-attention
                x_transposed = x.transpose(1, 2)
                raw_weights = x @ x_transposed
                weights = torch.softmax(raw_weights, dim=2)
                x = weights @ x
                
                # Global max pool and linear classification
                x_maxp = x.max(dim=1)[0]
                x = self.linear(x_maxp)
                
                return x










main()


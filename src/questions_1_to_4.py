import numpy as py
import wget
import data_trf as data
import torch

def main():
    # coding by hand at the moment for learning purposes, might be smart to make a class later to structure code :-)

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
        


main()


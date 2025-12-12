import gensim.downloader as api

model = api.load("glove-wiki-gigaword-50")


cat_vector = model["cat"]
meow_vector = model["meow"]
bark_vector = model["bark"]

cat_dog_vector = cat_vector - meow_vector + bark_vector

model.most_similar(positive=cat_dog_vector, topn=10)


import numpy as np
import math

cat_dog_vector.shape = np.array(cat_dog_vector, dtype="int64")

position = np.zeros(50, dtype="float64")
for i in range(50):
    if i % 2 == 0:
        position[i] = math.sin(i / 10000 ** (2 * math.pi / 50))
    else:
        position[i] = math.cos(i / 10000 ** (2 * math.pi / 50))


meaning_position = cat_dog_vector + position

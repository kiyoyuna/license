import numpy as np
import cv2
import os

class SimpleDatasetLoader:
    def __init__(self, preprocessors=None):
        # Store the image preprocessors
        self.preprocessors = preprocessors

        # if the preprocessors are None, initialize them as an empty list
        if self.preprocessors is None:
            self.preprocessors = []

    def load(self, imagePaths, verbose=500, grayscale=False):
        # initialize the list of feature and labels
        data = []
        labels = []

        # loop over the input images
        for (i, imagePath) in enumerate(imagePaths):
            # load the image and extract the class label
            image = cv2.imread(imagePath)
            if grayscale:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            label = imagePath.split(os.path.sep)[-2]

            # apply preprocessors
            for p in self.preprocessors:
                image = p.preprocess(image)

            data.append(image)
            labels.append(label)

            # show progress
            if verbose > 0 and i > 0 and (i + 1) % verbose == 0:
                print("[INFO] processed {}/{}".format(i + 1, len(imagePaths)))

        return np.array(data), np.array(labels)

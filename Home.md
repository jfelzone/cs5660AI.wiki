# Welcome to the cs5660_AI Instagram Github Wiki!

This was my final class project for our Intelligent Systems class.
For this project my goal was to analyze and model the growing explosive social media website Instagram.

###The Question: 
is there an underlying model beneath the pixels of every Instagram account that could be extracted through image recognition and image modeling to successfully predict the number of likes that a user would get on a new image added to their account?

###The Objective:
to create an intelligent system that can look at a new user's picture and predict the number of likes it would receive.

### The Approach:

My initial approach for this project was to use Artificial Neural Networks to analyze images and see if an underlying model existed on the appearance of an image within a user account to successfully determine the success that a given image would have.

Neural Network Structure:
![alt text](https://github.com/jfelzone/cs5660_AI/blob/master/images/neural_net.jpeg "Neural Network")

The first thing needed was to gather the data. To gather the data I implemented two main libraries and techniques. I used pyautogui, pytesseract, and PIL to gather my images from Instagram.

```python
import pyautogui
import pytesseract
from PIL import Image
```

### Gathering the Data:
Before using the three libraries above I actually attempted to use the Instagram API, but quickly read and discovered that the number of API calls I could make an hour simply wasn't going to be enough for the amount of data that I wished to collect. Thus my reasoning for using the above libraries.

Pyautogui is a python library that allows for the manipulation and usage of the gui features of your computer (such as your mouse and keyboard). I used this library (along with PIL imaging library) to manipulate the browser on my computer screen to scroll through instagram accounts, and take screenshots of each picture within the account. This was how I gathered my images.

I then used pytesseract to extract the number of likes from the screenshots that I took. The library is a wrapper to Google's OCR and allows for text extraction from images. With enlarged and zoomed screenshots I gained very high accuracy in being able to extract likes from an image. Essentially I was detecting the below piece highlighted in red:

#####pytesseract like extraction:
![alt text](https://github.com/jfelzone/cs5660_AI/blob/master/images/likeExtract.png "like extract")

A video of the file **gatherInsta.py** in action can be seen below: (this shows the gui manip in action, click image to follow link to YouTube)

[![IMAGE ALT TEXT HERE](http://img.youtube.com/vi/hiEfYRPM93M/0.jpg)](http://www.youtube.com/watch?v=hiEfYRPM93M)

### Pre-Processing Observations, Account Behavor Analysis:

Now, with the data in my hand, I was ready to jump into the algorithm and prediciton analysis of the data. However, before doing this, I did an inital analysis on the behavior of various accounts over time. This is shown in the **accountPlotsOverTime.py** file.
within this file I used the following libraries:
```python
import matplotlib.pyplot as plt
import numpy as np
import time
```
Using matplot lib I was able to generate several scatter plot graphs as well as numpy to calculate the behavor of an account over time. What was observed is that typically speaking an account that has gained traction will have the following scatter plot representation:

![alt text](https://github.com/jfelzone/cs5660_AI/blob/master/images/plotOverTimeNeg.png "negative regression")

We can observe from this image that typically as an account gains traction the increase in likes over time generally increases. As the x axis increases on the graph we are seeing a further and further look back in time for the given Instagram account.
About 70% of the accounts that I pulled data for had the following format with a negative slope on the regression line.
However there were a few with the following format as well:
![alt text](https://github.com/jfelzone/cs5660_AI/blob/master/images/plotOverTimePos.png "positive regression")

As we can observe, there is very little correlation amongst the images as well as a positive regression line. This would lead us to assume that there will be inherant errer within our results as we do not have images that seem to follow and overly distinct pattern. Thus, initally I hypothesized that our margin of error could be quite large on images that do not follow a consisten like count over time.

### The Meat of It: Algorithm Time:

The first neural network library that I used was a python Neural Network library called PyBrain. The usage for this library can be seen in the following file **neuralNetwork.py**
To import pybrain the following import statements were use:

```python
import pyautogui
from pybrain.datasets.supervised import SupervisedDataSet 
from pybrain.tools.shortcuts import buildNetwork
from pybrain.supervised.trainers import BackpropTrainer
import cv2
import time
import math
```

These imports allowed me to build a neural network within pybrain. I used cv2 to read in images and then convert them into one dimensional arrays of RGB pixel values.

We can see the code in the file starting on line 73 which added samples to the neural network based on the loadImage function that generated the list/array of pixel values:

```python
for i in range(0,21):
		try:
			ds.addSample(loadImage(imgdirectory+'img_'+str(i)+'.png'), (imgHash['img_'+str(i)+'.png'],))
		except:
			print "Image does not exist, cannot be added to training data"

	trainer = BackpropTrainer(net, ds)
	error = 10
	iteration = 0
	while error > 0.001:
		error = trainer.train()
		iteration += 1
		print "Iteration: {0} Error {1}".format(iteration, error)
```

This library was moderately successful when tested. I had an average margin of error of 30.3% prediction. This metric was derived from scientific error based on the comparison of the actual result and the experimental result and then calculating the error between them. This was a fairly small margin however I was only able to train 20 images in 6.7 hours.
I needed to find something better.

###The Sci-Kit Learn Stack:

At this point in my project I decided I would try to use Sci-Kit learn to test the speed performance in comparison to PyBrain. PyBrain was advertised to be extremely fast and scalable, thus I assumed it would be one of the better libraries, and Sci-Kit learn says on its documentation page that it is not industry speed standard. However, after reading that Sci-Kit learn is built on top of numpy and scipy I figured there was potential for not only a higher performance in speed, but also an increased performance in accuracy. 

Thus, I created the following first test file using Sci-Kit Learn: **sciKitNeuralNetwork.py**
I needed to import the following lines of code to run the algorithm:
```python
from sklearn.neural_network import MLPClassifier
import time
import cv2
import random
```

In order to call the Neural Network classifier (MLP; Multi-Layered Perceptron) I ran the following code on lines 78 and 79:

```python
clf = MLPClassifier(activation='logistic', solver='lbfgs', alpha=0.001, hidden_layer_sizes=(35, 20), random_state=1, max_iter=1000)
	clf.fit(X, y)
```

I loaded the images the same way as I did using PyBrain and found a drastic speed boost using Sci-Kit learn. I could load 4 times as many images in a sixth of the time.
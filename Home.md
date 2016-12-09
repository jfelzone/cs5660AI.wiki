# Welcome to the cs5660_AI Instagram Github wiki!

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

A video of the file *_gatherInsta.py_* in action can be seen below: (this shows the gui manip in action, click image to follow link to YouTube)

[![IMAGE ALT TEXT HERE](http://img.youtube.com/vi/hiEfYRPM93M/0.jpg)](http://www.youtube.com/watch?v=hiEfYRPM93M)


The first neural network library that I used was a python Neural Network library called PyBrain. The usage for this library can be seen in the 

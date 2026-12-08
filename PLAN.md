# Plan

The steps in order, each with a check. Do not move on until the check holds.
Steps marked **[me]** are my decisions.

## Part A: before training

**1. Photograph every lunch, starting now.**
These photos test the model on my real lunches.
Check: a photo of every lunch from now on.

**2. [me] Meal types.**
About 6 to 10 broad types, each with a sentence on what belongs in it. The
model learns exactly these types, so they are decided before training.
Check: I can sort each of my own lunch photos into a type without hesitating.

**3. [me] Training photos.**
Food-101 dishes grouped into my meal types, stored on Google Drive.
Check: a count of photos per type, printed by code.

## Part B: the model, on Google Colab

**4. Colab notebook.**
The notebook takes the code from GitHub and the photos from Google Drive.
Check: it runs from start to end on a small sample.

**5. Fine-tune ResNet18.**
Start from the pretrained ImageNet weights.
Check: test accuracy and a confusion matrix, printed by code.

**6. Test on my own lunch photos.**
Check: accuracy on my photos, printed next to the test accuracy.

**7. Export the model for the web app.**
Check: the web app's self-test shows that the browser gives the same answers
as Python.

## Part C: rules and web app

**8. [me] Dinner suggestions and rules.**
What the app can suggest, how it chooses, what the check-in answer changes,
and what the Friday report shows. This can be written while the model trains
in Part B.
Check: I can work out by hand what the app should suggest for three example
days.

**9. First version of the web app.**
Photo, then meal type, then one dinner suggestion. Published on GitHub Pages.
After the photo, the app asks whether the category is right. If not, the
categories appear and I choose the right one; the model's second guess is
shown first and bigger. The app uses the category I chose. One of the
choices is "other": then the app asks whether I want to write what I ate,
and writing it is optional. In the Friday report, an "other" lunch shows what
I wrote, or just "other". One of the rules says what to suggest after an
"other" lunch.
Check: it opens and works in my phone's browser.

**10. History and check-in.**
Stored in the browser on my phone. At the check-in, if I did not follow the
suggestion, I choose what I had instead. One of the choices is "other", with
no typing.
Check: the history is right, and the suggestions use it.

**11. Friday report.**
What I ate this week, and suggestions for the weekend. A test button opens the
report on any day, so it can be checked before Friday.
Check: it shows on a Friday and matches the history. Before Friday, the test
button shows it and it matches the history.

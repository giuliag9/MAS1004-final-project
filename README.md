# SupPerla

MAS1004 final project.

SupPerla is a web app that suggests what to have for dinner, based on a photo
of your lunch. Its name joins "supper" and Perla, the cat chef in the app.

## Why

After a busy day, having to also think about what to eat for dinner can be one
more struggle, and it takes extra mental effort. This app wants to help with
that decision, so you don't have to think about it.

It is made for me, and for students who are busy and don't want to think about
what to eat. It is not a health app: it gives no calories and no
encouragement to eat healthy food. It is simple to use and quick.

## How to use it

1. Take a photo of your lunch.
2. The app tells you what to have for dinner.
3. The next time you use it, the app asks whether you followed its suggestion,
   or what you actually ate. It never assumes you followed the suggestion.
4. On Friday, the app shows a report of what you ate during the week, with
   suggestions for the weekend.

## How it works

- **The model:** a pretrained image model, fine-tuned to recognise broad types
  of meals. It runs inside the web app, in the browser.
- **The suggestions:** rules that I wrote myself, not an AI chatbot. They use
  the type of meal you had for lunch and your answers from earlier days.
- **Your data:** everything stays on your phone.

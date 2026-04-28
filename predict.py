from src.inference.predictor import SentimentPredictor

predictor = SentimentPredictor('models/checkpoints/best')

texts = [
    'This movie was absolutely amazing!',
    'I hated every minute of this film.',
    'The food was delicious and the service was great.',
    'Worst experience I have ever had.',
    'I love this product, highly recommend it!',
    'This is the worst thing I have ever bought.',
    'Absolutely brilliant performance by the cast.',
    'Terrible and boring from start to finish.',
]

print('\n--- Sentiment Predictions ---\n')
for text in texts:
    result = predictor.predict(text)
    label = result['label']
    score = result['score']
    icon = '[+]' if label == 'POSITIVE' else '[-]'
    print(f'{icon} {label} ({score:.2%}) -- {text}')

print('\nDone!')
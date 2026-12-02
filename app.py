from pathlib import Path
import json
import math

import gradio as gr
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent
INFO = json.loads((ROOT / 'model_info.json').read_text(encoding='utf-8'))
if sklearn.__version__ != INFO['sklearn_version']:
    raise RuntimeError('Install the scikit-learn version in requirements.txt before loading the model.')
# Load only the trusted artifact created by our own training notebook.
MODEL = joblib.load(ROOT / 'model.joblib')


def predict_price(neighbourhood, room_type, property_type, accommodates, bedrooms, beds, bathrooms, minimum_nights):
    values = {'neighbourhood_cleansed': neighbourhood, 'room_type': room_type, 'property_type': property_type,
              'accommodates': accommodates, 'bedrooms': bedrooms, 'beds': beds,
              'bathrooms_count': bathrooms, 'minimum_nights': minimum_nights}
    for key, choices in INFO['choices'].items():
        if values[key] not in choices:
            raise ValueError(f'Select a valid {key.replace("_", " ")}.')
    for key, bounds in INFO['numeric_limits'].items():
        label = key.replace('_', ' ')
        try:
            number = float(values[key])
        except (TypeError, ValueError):
            raise ValueError(f'Enter a number for {label}.') from None
        low, high = bounds
        if not math.isfinite(number) or not max(0,low) <= number <= high:
            raise ValueError(f'{label.capitalize()} must be between {max(0,low):g} and {high:g}.')
        if key != 'bathrooms_count' and not number.is_integer():
            raise ValueError(f'{label.capitalize()} must be a whole number.')
        if key == 'bathrooms_count' and not (number*2).is_integer():
            raise ValueError('Use whole or half bathrooms.')
        values[key] = number
    row = pd.DataFrame([values], columns=INFO['features'])
    price = float(MODEL.predict(row)[0])
    local = next((r for r in INFO['local_medians'] if r['neighbourhood_cleansed'] == neighbourhood and r['room_type'] == room_type), None)
    labels = ['Model estimate', 'Room type median', 'Bangkok median']
    prices = [price, INFO['room_medians'][room_type], INFO['training_median_thb']]
    if local:
        labels.insert(1, 'District + room median')
        prices.insert(1, local['median'])
        note = f"Local comparison: {local['count']:,} in-scope training listings in this district and room type."
    else:
        note = 'Too few training examples for a district-and-room-type median; citywide room median shown instead.'
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    bars = ax.barh(labels[::-1], prices[::-1], color=['#b6c3cb']*(len(prices)-1)+['#008c95'])
    ax.bar_label(bars, labels=[f'฿{p:,.0f}' for p in prices[::-1]], padding=5)
    ax.set_xlim(0, max(prices)*1.25)
    ax.set_xlabel('THB per night')
    ax.spines[['top','right','left']].set_visible(False)
    fig.tight_layout()
    plt.close(fig)
    summary = f'## ฿{price:,.0f} / night\nEstimated advertised nightly price. Use it as a starting benchmark, not a guaranteed booking price.\n\n{note}'
    return summary, fig


def on_predict(*args):
    try:
        return predict_price(*args)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None


def number(label, key, value):
    low, high = INFO['numeric_limits'][key]
    return gr.Number(label=label, value=value, minimum=max(0,low), maximum=high, precision=None if key=='bathrooms_count' else 0)


with gr.Blocks(title='Bangkok Airbnb Nightly Price Predictor', analytics_enabled=False) as demo:
    gr.Markdown('# Bangkok Airbnb Nightly Price Predictor\n**The Teletubbies · ICT336 Section 131**\nEstimate an advertised nightly price before publishing a new listing.')
    with gr.Row():
        with gr.Column():
            area = gr.Dropdown(INFO['choices']['neighbourhood_cleansed'], value='Khlong Toei', label='Neighbourhood / district')
            room = gr.Dropdown(INFO['choices']['room_type'], value='Entire home/apt', label='Room type')
            prop = gr.Dropdown(INFO['choices']['property_type'], value='Entire condo', label='Property type')
            with gr.Row():
                guests = number('Guests', 'accommodates', 2)
                bedrooms = number('Bedrooms', 'bedrooms', 1)
                beds = number('Beds', 'beds', 1)
            with gr.Row():
                baths = number('Bathrooms (0.5 increments)', 'bathrooms_count', 1)
                stay = number('Minimum nights', 'minimum_nights', 1)
            submit = gr.Button('Estimate nightly price', variant='primary')
        with gr.Column():
            result = gr.Markdown('Enter your property details to get an estimate.')
            chart = gr.Plot(label='Compare advertised prices')
    submit.click(on_predict, [area, room, prop, guests, bedrooms, beds, baths, stay], [result, chart])
    gr.Examples(examples=[['Khlong Toei','Entire home/apt','Entire condo',2,1,1,1,1],
                          ['Khlong Toei','Private room','Private room in condo',2,1,1,1,1],
                          ['Vadhana','Entire home/apt','Entire condo',4,2,2,2,1]],
                inputs=[area,room,prop,guests,bedrooms,beds,baths,stay], cache_examples=False)
    gr.Markdown(f'''### About the model
**{INFO['model'].title()}** · Tuned training CV MAE: ฿{INFO['cv_mae_thb']:,.2f} · Final holdout MAE: ฿{INFO['holdout_mae_thb']:,.2f} · Holdout median baseline MAE: ฿{INFO['holdout_baseline_mae_thb']:,.2f} · Improvement: {INFO['improvement_pct']:.2f}%.

Source: [Inside Airbnb — Bangkok, 22 September 2026](https://insideairbnb.com/get-the-data/) (CC BY 4.0). The model was trained on listings priced ฿300–฿10,000. It does not predict occupancy, actual transactions, revenue or seasonal prices. Errors vary across room types; luxury and unusual properties may be poorly estimated. The app does not intentionally save inputs or ask for personal information. The hosting service may retain operational logs.''')

if __name__ == '__main__':
    demo.launch()

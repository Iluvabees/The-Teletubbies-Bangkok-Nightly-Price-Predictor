from pathlib import Path
import json
import math
import os
from html import escape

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
    fig, ax = plt.subplots(figsize=(7.0, 2.65), facecolor='#ffffff')
    ax.set_facecolor('#ffffff')
    bars = ax.barh(labels[::-1], prices[::-1], height=.48,
                   color=['#cbd5e1']*(len(prices)-1)+['#087f83'])
    ax.bar_label(bars, labels=[f'{p:,.0f}' for p in prices[::-1]], padding=7,
                 color='#18324a', fontsize=10, fontweight='medium')
    ax.set_xlim(0, max(prices)*1.30)
    ax.set_xlabel('THB per night', color='#64748b', fontsize=9)
    ax.tick_params(axis='both', length=0, labelcolor='#475569', labelsize=9)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color='#e9eef3', linewidth=.8)
    fig.tight_layout(pad=1.0)
    plt.close(fig)
    summary = f"""<div class="estimate-card"><div class="eyebrow">ESTIMATED NIGHTLY PRICE</div>
      <div class="estimate-value">฿{price:,.0f}<span> / night</span></div>
      <div class="estimate-location">{escape(neighbourhood)} · {escape(room_type)}</div>
      <div class="estimate-note">{escape(note)}</div></div>"""
    return summary, fig


def on_predict(*args):
    try:
        return predict_price(*args)
    except ValueError as exc:
        raise gr.Error(str(exc)) from None


def number(label, key, value):
    low, high = INFO['numeric_limits'][key]
    return gr.Number(label=label, value=value, minimum=max(0,low), maximum=high, precision=None if key=='bathrooms_count' else 0)


# Keep all styles local: no external fonts, images or tracking scripts.
CSS = """
.gradio-container {max-width: 1240px !important; margin: 0 auto !important; padding: 24px 28px !important; background: #f3f6f9 !important; color: #172b42 !important; font-family: system-ui, -apple-system, 'Segoe UI', sans-serif !important;}
#hero {padding: 0 !important; border: none !important; background: transparent !important;}
.hero-banner {position: relative; overflow: hidden; padding: 30px 34px; border-radius: 24px; background: radial-gradient(ellipse at 90% 0%, #146e78 0%, transparent 52%), linear-gradient(120deg, #0a2038, #133f53); color: #fff; box-shadow: 0 12px 32px #102a4320;}
.hero-banner:after {content:''; position:absolute; right:-55px; bottom:-110px; width:340px;height:340px; border:1px solid #ffffff26; border-radius:50%; box-shadow: 0 0 0 32px #ffffff0b, 0 0 0 68px #ffffff08; pointer-events:none;}
.hero-banner h1 {font-size: clamp(30px,4vw,49px); line-height:1.06; font-weight:760; letter-spacing:-1.8px; margin: 12px 0; color:#fff !important; max-width:750px;}
.hero-banner h1 em {color:#83e4da; font-style:normal;}
.hero-banner p {font-size:15px; line-height:1.6; color:#dbe9ef !important; max-width:650px; margin: 0 0 16px;}
.brandline {font-size:11px; letter-spacing:2px; font-weight:750; color:#a6e9e2; text-transform:uppercase;}
.hero-tags {display:flex; flex-wrap:wrap; gap:9px;}
.hero-tags span {border:1px solid #ffffff35; background:#ffffff0c; padding:6px 10px; border-radius:99px; font-size:11px; color:#e7f4f5;}
#workspace {gap:18px !important; align-items:stretch !important;}
.panel {background:#fff !important; border:1px solid #e2e8f0 !important; border-radius:20px !important; padding:20px !important; box-shadow:0 5px 24px #172b420a;}
.section-kicker {font-size:11px; font-weight:750; letter-spacing:1.6px; color:#087f83; margin-bottom:6px;}
.section-heading {font-size:23px; font-weight:750; letter-spacing:-.6px; color:#142c43; margin-bottom:4px;}
.section-desc {font-size:13px; color:#64748b; line-height:1.55; margin-bottom:8px;}
#estimate-btn {background:linear-gradient(100deg,#087f83,#0e636f) !important; color:#fff !important; border:0 !important; min-height:48px; font-weight:700; border-radius:12px !important; box-shadow:0 5px 12px #087f8326;}
#estimate-btn:hover {filter:brightness(1.1);}
#result-html {border:0 !important; padding:0 !important; background:transparent !important;}
.estimate-card {border-radius:16px; background:linear-gradient(135deg,#e7f8f4,#f5fafb); border:1px solid #cbe9e3; padding:20px;}
.eyebrow {color:#087278; font-size:11px; font-weight:800; letter-spacing:1.4px;}
.estimate-value {font-size:clamp(36px,5vw,55px); line-height:1.2; letter-spacing:-2px; font-weight:800; color:#0a565e; margin:8px 0 4px;}
.estimate-value span {font-size:15px; letter-spacing:0; font-weight:500; color:#52717a;}
.estimate-location {font-size:14px; color:#214653; font-weight:650;}
.estimate-note {font-size:12px; color:#526d76; margin-top:12px; line-height:1.55;}
.comparison-heading {font-size:14px; font-weight:700; color:#214653; margin:6px 0 0;}
#comparison-plot {border:0 !important; background:white !important;}
#scenarios {gap:8px !important;}
.scenario-button {background:#f4f8fb !important; border:1px solid #dbe5ed !important; color:#214653 !important; border-radius:10px !important; font-size:12px !important; white-space:normal !important; min-height:44px;}
.scenario-button:hover {border-color:#087f83 !important; background:#eaf7f5 !important;}
.metric-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; margin:14px 0;}
.metric {padding:16px; border:1px solid #e0e8ed; border-radius:14px; background:#f8fafc;}
.metric strong {font-size:clamp(20px,3vw,30px); color:#0a565e; display:block; letter-spacing:-.6px;}
.metric small {font-size:12px; color:#64748b; display:block; margin-top:4px;}
.notice {padding:12px 15px; border-radius:12px; background:#f1f5f9; color:#475569; font-size:12px; line-height:1.6;}
.footer-text {font-size:12px; color:#64748b; padding:8px 0 4px; text-align:center;}
@media(max-width:680px){.gradio-container{padding:12px !important}.hero-banner{padding:24px 20px}.panel{padding:15px !important}.metric-grid{gap:6px}.metric{padding:10px}.metric small{font-size:10px}}
"""

THEME = gr.themes.Soft(primary_hue='teal', secondary_hue='slate', neutral_hue='slate', font=['system-ui','Segoe UI','sans-serif']).set(
    body_background_fill='#f3f6f9', body_background_fill_dark='#f3f6f9',
    body_text_color='#172b42', body_text_color_dark='#172b42',
    block_background_fill='#ffffff', block_background_fill_dark='#ffffff',
    block_label_text_color='#475569', block_label_text_color_dark='#475569',
    block_title_text_color='#172b42', block_title_text_color_dark='#172b42',
    input_background_fill='#f8fafc', input_background_fill_dark='#f8fafc',
    input_border_color='#dbe5ed', input_border_color_dark='#dbe5ed',
    input_placeholder_color='#64748b', input_placeholder_color_dark='#64748b',
    border_color_primary='#e2e8f0', border_color_primary_dark='#e2e8f0',
    body_text_color_subdued='#64748b', body_text_color_subdued_dark='#64748b',
)

EXAMPLES = [
    ['Khlong Toei','Entire home/apt','Entire condo',2,1,1,1,1],
    ['Khlong Toei','Private room','Private room in condo',2,1,1,1,1],
    ['Vadhana','Entire home/apt','Entire condo',4,2,2,2,1],
]


def use_example(index):
    values = EXAMPLES[index]
    return (*values, *on_predict(*values))


with gr.Blocks(title='Bangkok Airbnb Nightly Price Predictor', analytics_enabled=False) as demo:
    gr.HTML("""<div class="hero-banner"><div class="brandline">BANGKOK / PRICE INTELLIGENCE &nbsp; · &nbsp; THE TELETUBBIES</div>
      <h1>Find your nightly <em>price.</em></h1><p>A machine-learning pricing benchmark for new Airbnb hosts in Bangkok. Enter your property details to explore an estimated advertised price and compare it with the local market.</p>
      <div class="hero-tags"><span>Bangkok · Thailand</span><span>September 2026 dataset</span><span>Random Forest model</span></div></div>""", elem_id='hero')
    with gr.Row(elem_id='workspace'):
        with gr.Column(scale=5, min_width=320, elem_classes=['panel']):
            gr.HTML('<div class="section-kicker">01 / PROPERTY DETAILS</div><div class="section-heading">Tell us about your listing</div><div class="section-desc">Choose the details you know before publishing your listing.</div>')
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
            submit = gr.Button('Estimate nightly price  →', variant='primary', elem_id='estimate-btn')
            gr.HTML('<div class="section-desc" style="margin:7px 0 0">QUICK DEMO SCENARIOS · select to fill and estimate</div>')
            with gr.Row(elem_id='scenarios'):
                ex1 = gr.Button('01 · 1-bed condo', elem_classes=['scenario-button'], min_width=80)
                ex2 = gr.Button('02 · Private room', elem_classes=['scenario-button'], min_width=80)
                ex3 = gr.Button('03 · Larger condo', elem_classes=['scenario-button'], min_width=80)
        with gr.Column(scale=6, min_width=320, elem_classes=['panel']):
            gr.HTML('<div class="section-kicker">02 / YOUR ESTIMATE</div><div class="section-heading">Price benchmark</div><div class="section-desc">Compare your estimate with advertised listing prices.</div>')
            result = gr.HTML('<div class="estimate-card"><div class="eyebrow">ESTIMATED NIGHTLY PRICE</div><div class="estimate-value">฿—<span> / night</span></div><div class="estimate-note">Select Estimate nightly price to calculate your benchmark.</div></div>', elem_id='result-html')
            gr.HTML('<div class="comparison-heading">Compare advertised prices</div>')
            chart = gr.Plot(show_label=False, elem_id='comparison-plot')
            gr.HTML('<div class="notice"><strong>Use as a starting point.</strong> This is an estimate of an advertised nightly price, not a guaranteed booking price or revenue forecast.</div>')
    inputs = [area, room, prop, guests, bedrooms, beds, baths, stay]
    submit.click(on_predict, inputs, [result, chart])
    ex1.click(lambda: use_example(0), None, inputs + [result, chart])
    ex2.click(lambda: use_example(1), None, inputs + [result, chart])
    ex3.click(lambda: use_example(2), None, inputs + [result, chart])
    with gr.Column(elem_classes=['panel']):
        gr.HTML(f"""<div class="section-kicker">03 / MODEL PERFORMANCE</div><div class="section-heading">About the model</div>
        <div class="section-desc">Tuned Random Forest · evaluated on {INFO['holdout_rows']:,} held-out Bangkok listings</div>
        <div class="metric-grid"><div class="metric"><strong>฿{INFO['holdout_mae_thb']:,.0f}</strong><small>Final test MAE</small></div><div class="metric"><strong>฿{INFO['holdout_baseline_mae_thb']:,.0f}</strong><small>Baseline test MAE</small></div><div class="metric"><strong>{INFO['improvement_pct']:.1f}%</strong><small>Lower MAE vs baseline</small></div></div>
        <div class="notice">The model improved on the baseline by more than 20%, but did not reach our ฿500 MAE target. MAE describes average absolute error; it is not an individual prediction interval.</div>""")
        gr.Markdown('''**Data & limitations:** [Inside Airbnb — Bangkok, 22 September 2026](https://insideairbnb.com/get-the-data/) (CC BY 4.0). Trained on advertised prices of ฿300–฿10,000. Does not predict occupancy, revenue, actual transactions or seasonal prices. Errors vary by room type; unusual and luxury properties may be poorly estimated. The application does not intentionally store inputs or request personal information. Hosting infrastructure may retain operational logs.''')
    gr.HTML('<div class="footer-text">THE TELETUBBIES &nbsp; · &nbsp; ICT336 SECTION 131 &nbsp; · &nbsp; Academic ML project, not affiliated with Airbnb</div>')

if __name__ == '__main__':
    demo.launch(theme=THEME, css=CSS, server_name=os.getenv('GRADIO_SERVER_NAME','0.0.0.0'), server_port=int(os.getenv('PORT',os.getenv('GRADIO_SERVER_PORT','7860'))))

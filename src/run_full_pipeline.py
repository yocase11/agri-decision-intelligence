import os
import sys
import pandas as pd

# support direct execution from project root
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.price_pipeline import load_price_data, clean_price_data, run_crop_pipeline, save_model
from src.decision_support import run_decision_support, save_decision_report


def load_and_prepare_price_data(path):
    raw = pd.read_csv(path)
    raw['QuarterLabel'] = raw['Year'].astype(str) + raw['Quarter'].str.replace('.*Q', 'Q', regex=True)
    pivot = raw.pivot_table(index='QuarterLabel', columns='Crop', values='Final_Price', aggfunc='mean').reset_index()
    pivot['Quarter'] = pivot['QuarterLabel']
    pivot['quarter_date'] = pd.PeriodIndex(pivot['Quarter'], freq='Q').to_timestamp('D', how='start')
    return clean_price_data(pivot)


def run_full_pipeline(dataset_path, model_dir, crops=None, forecast_steps=4, test_steps=4, farmer_dataset=None, warehouse_dataset=None):
    if crops is None:
        crops = ['Onion', 'Tomato', 'Rice']

    os.makedirs(model_dir, exist_ok=True)

    df = load_and_prepare_price_data(dataset_path)

    # Convert all prices to ₹ per kg
    if 'Rice' in df.columns:
        df['Rice'] = df['Rice'] / 144.0

    summary = []

    for crop in crops:
        print(f"Running pipeline for {crop}...")
        result = run_crop_pipeline(df, crop, forecast_steps=forecast_steps, test_steps=test_steps)
        best_name = result['best_model']
        best_model = result['arima' if best_name == 'arima' else 'sarima']['model']
        model_path = os.path.join(model_dir, f"{crop.lower()}_best.pkl")
        save_model(best_model, model_path)

        summary.append({
            'crop': crop,
            'best_model': best_name,
            'forecast': result['ensemble'].tolist(),
            'forecast_validation': result.get('forecast_validation', {}),
            'arima_metrics': result['arima']['metrics'],
            'sarima_metrics': result['sarima']['metrics'],
            'lstm_metrics': result['lstm']['metrics'],
            'model_path': model_path,
        })

        print(f"{crop} finished: best={best_name} -> saved {model_path}\n")

    out_path = os.path.join(model_dir, 'forecast_summary.csv')
    out_df = pd.DataFrame([{
        'crop': row['crop'],
        'best_model': row['best_model'],
        'future_1': row['forecast'][0],
        'future_2': row['forecast'][1],
        'future_3': row['forecast'][2],
        'future_4': row['forecast'][3],
        'arima_mae': row['arima_metrics']['mae'],
        'arima_rmse': row['arima_metrics']['rmse'],
        'arima_mape': row['arima_metrics']['mape'],
        'sarima_mae': row['sarima_metrics']['mae'],
        'sarima_rmse': row['sarima_metrics']['rmse'],
        'sarima_mape': row['sarima_metrics']['mape'],
        'lstm_mae': row['lstm_metrics']['mae'],
        'lstm_rmse': row['lstm_metrics']['rmse'],
        'lstm_mape': row['lstm_metrics']['mape'],
    } for row in summary])
    out_df.to_csv(out_path, index=False)
    print(f"Forecast summary saved to {out_path}")

    decision_report = run_decision_support(summary, df, farmer_dataset=farmer_dataset, warehouse_dataset=warehouse_dataset)
    decision_path = os.path.join(model_dir, 'decision_report.json')
    save_decision_report(decision_report, decision_path)
    print(f"Decision report saved to {decision_path}")

    return {'forecast_summary': summary, 'decision_report_path': decision_path}


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Run full price forecasting pipeline for crops')
    parser.add_argument('--dataset', type=str, default=r'C:\Users\yoges\agrii\price dataset (1).csv', help='Path to price dataset')
    parser.add_argument('--model-dir', type=str, default=r'C:\Users\yoges\agrii\models', help='Directory to save models and summaries')
    parser.add_argument('--crops', type=str, default='Onion,Tomato,Rice', help='Comma-separated crop list')
    parser.add_argument('--forecast-steps', type=int, default=4, help='Forecast horizon (quarters)')
    parser.add_argument('--test-steps', type=int, default=4, help='Validation steps based on tail data')
    parser.add_argument('--farmer-dataset', type=str, default=r'C:\Users\yoges\agrii\farmer_crop_dataset (1).csv', help='Farmer dataset for quantity estimation')
    parser.add_argument('--warehouse-dataset', type=str, default=r'C:\Users\yoges\agrii\tamilnadu_full_warehouse_dataset (1).csv', help='Warehouse dataset for storage optimization')
    args = parser.parse_args()

    crop_list = [c.strip() for c in args.crops.split(',') if c.strip()]
    results = run_full_pipeline(
        args.dataset,
        args.model_dir,
        crops=crop_list,
        forecast_steps=args.forecast_steps,
        test_steps=args.test_steps,
        farmer_dataset=args.farmer_dataset,
        warehouse_dataset=args.warehouse_dataset,
    )
    print('\nFull pipeline completed:')
    print(results)

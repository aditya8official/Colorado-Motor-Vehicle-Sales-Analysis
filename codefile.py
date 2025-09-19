import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose

import warnings
warnings.filterwarnings("ignore")



BASE_DIR = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(BASE_DIR, 'colorado_motor_vehicle_sales.csv')
df = pd.read_csv(file_path) 


print(df.head())


print("\nMissing values:\n", df.isnull().sum())
df.dropna(inplace=True)


df.columns = df.columns.str.strip().str.lower()


df['period'] = df['year'].astype(str) + ' Q' + df['quarter'].astype(str)


df['date'] = pd.to_datetime(df['year'].astype(str) + 'Q' + df['quarter'].astype(str))
quarterly_sales = df.groupby('date')['sales'].sum()


plt.figure(figsize=(10, 5))
quarterly_sales.plot()
plt.title("Total Motor Vehicle Sales Over Time (Quarterly)")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("sales_trend.png") 
plt.close()

decomposition = seasonal_decompose(quarterly_sales, model='multiplicative', period=4)
decomposition.plot()
plt.tight_layout()
plt.savefig("seasonal_decompose.png")
plt.close()


model = ARIMA(quarterly_sales, order=(5,1,0))
model_fit = model.fit()
forecast = model_fit.forecast(steps=4)

forecast_df = pd.DataFrame({
    'Quarter': pd.date_range(start=quarterly_sales.index[-1] + pd.DateOffset(months=3), periods=4, freq='Q'),
    'Forecasted_Sales': forecast
})


df['county'] = df['county'].astype('category').cat.codes


X = df[['year', 'quarter', 'county']]
y = df['sales']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred = rf_model.predict(X_test)


rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"\nRandom Forest RMSE: {rmse:.2f}")


eval_df = pd.DataFrame({
    'Model': ['Random Forest'],
    'RMSE': [rmse]
})


with pd.ExcelWriter('motor_vehicle_sales_report.xlsx') as writer:
    df.to_excel(writer, sheet_name='Cleaned Data', index=False)
    quarterly_sales.to_frame('Sales').to_excel(writer, sheet_name='Quarterly Sales')
    forecast_df.to_excel(writer, sheet_name='Forecast', index=False)
    eval_df.to_excel(writer, sheet_name='Model Evaluation', index=False)

print("\n Excel report saved as 'motor_vehicle_sales_report.xlsx'")
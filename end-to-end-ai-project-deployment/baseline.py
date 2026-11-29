from pathlib import Path
import csv,json,math
BASE=Path(__file__).resolve().parent
def load(name):
 with (BASE/'data'/name).open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (BASE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

from engine import predict
for r in load('example_requests.csv'):
 result=predict(int(r['tenure_months']),float(r['monthly_charges_usd']));assert 0<=result['churn_probability']<=1
for bad in [(-1,60),(5,501),(True,20),(3,float('nan'))]:
 try:predict(*bad)
 except ValueError:pass
 else:raise AssertionError('Invalid input accepted')
print('Offline inference and invalid-input checks passed; no server started')

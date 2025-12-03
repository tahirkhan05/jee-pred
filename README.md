# 🎯 JEE Percentile & Rank Predictor

A machine learning-based web app that predicts JEE Main percentile and All India Rank based on marks.

**Live Demo:** [Your Cloudflare Pages URL]

---

## 🚀 Tech Stack

| Component | Technology |
|-----------|------------|
| Frontend | HTML, CSS, JavaScript |
| API | Cloudflare Workers |
| ML Model | scikit-learn (Polynomial Regression) |
| Hosting | Cloudflare (100% Free) |

---

## 📁 Project Structure

```
JEE_Pred/
├── api/
│   ├── worker.js       # Cloudflare Worker with trained model
│   └── wrangler.toml   # Cloudflare config
├── dataset/
│   └── jee_data.csv    # Training data (100 rows)
├── frontend/
│   └── index.html      # Web UI
├── model/
│   ├── train_model.py  # Model training script
│   ├── model.pkl       # Trained model
│   └── requirements.txt
└── README.md
```

---

## 📊 Dataset

The `jee_data.csv` contains 100 data points with:

| Column | Range | Description |
|--------|-------|-------------|
| marks | 3-300 | Total marks |
| physics | 1-100 | Physics marks |
| chemistry | 1-100 | Chemistry marks |
| maths | 1-100 | Maths marks |
| percentile | 0.0001-99.99 | Percentile score |
| rank | 100-1,024,950 | All India Rank |

---

## 🤖 Model Details

- **Algorithm:** Polynomial Regression (degree=2)
- **Features:** marks, physics, chemistry, maths + polynomial terms
- **Targets:** percentile, rank
- **R² Score:** ~0.94 (test set)

The model coefficients are extracted and embedded directly in `worker.js` for serverless deployment.

---

## 🛠️ Local Development

### Train the Model
```bash
cd model
pip install -r requirements.txt
python train_model.py
```

### Extract Model Coefficients (for worker.js)
```bash
cd model
python -c "import pickle; d=pickle.load(open('model.pkl','rb')); print('PERCENTILE_INTERCEPT =', d['model_percentile'].intercept_); print('PERCENTILE_COEF =', list(d['model_percentile'].coef_)); print(); print('RANK_INTERCEPT =', d['model_rank'].intercept_); print('RANK_COEF =', list(d['model_rank'].coef_))"
```

### Deploy API to Cloudflare
```bash
cd api
npm install -g wrangler
wrangler login
wrangler deploy
```

### Test API
```bash
curl -X POST https://jee-predictor-api.jee-pred.workers.dev/predict \
  -H "Content-Type: application/json" \
  -d '{"marks":250,"physics":85,"chemistry":80,"maths":85}'
```

---

## 📈 Sample Predictions

| Marks | Percentile | Rank |
|-------|------------|------|
| 280 | 99.99% | 1 |
| 250 | 98.71% | 11,742 |
| 200 | 84.11% | 156,847 |
| 150 | 64.38% | 356,815 |
| 100 | 39.53% | 611,669 |

---

## 💰 Cost

**$0** - Completely free using Cloudflare's free tier:
- Workers: 100,000 requests/day
- Pages: Unlimited bandwidth

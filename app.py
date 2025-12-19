from flask import Flask, render_template, request
import os
import pandas as pd
from model_util import load_model, set_features, generate_random_features

app = Flask(__name__)

model = load_model()

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/dashboard')
def get_dashboard():
    return render_template('dashboard_view.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict_view():
    """
    Menangani halaman form prediksi (GET) dan hasil prediksi (POST).
    """
    
    features_names = set_features() 
    
    prediction_data = {
        "label": None,
        "class": None, 
        "confidence": None
    }
    
    if request.method == 'POST':
        try:
            features = {name: float(request.form.get(name)) for name in features_names}
        except ValueError:
            return "Error: Pastikan semua input adalah angka valid.", 400
            
        df = pd.DataFrame([features])
        df = df[features_names] 
        
        if model:
            try:
                # Prediksi Kelas (0 atau 1)
                pred_numeric = model.predict(df)[0]
                
                # Prediksi Probabilitas (Keyakinan)
                pred_proba = model.predict_proba(df)[0]
                
                # Hitung skor keyakinan
                confidence_score = pred_proba[pred_numeric] * 100
                
                
                if pred_numeric == 1:
                    prediction_data["label"] = "Satisfied (Puas) 😊"
                    prediction_data["class"] = "result-no" 
                else:
                    prediction_data["label"] = "Neutral / Dissatisfied (Tidak Puas) 😐"
                    prediction_data["class"] = "result-yes" 
                
                prediction_data["confidence"] = f"(Keyakinan: {confidence_score:.2f}%)"
                
            except Exception as e:
                print(f"Error saat prediksi: {e}")
                prediction_data["label"] = "Gagal melakukan prediksi."
                prediction_data["class"] = "result-yes" # Error = merah
        else:
            prediction_data["label"] = "Model tidak dapat dimuat."
            prediction_data["class"] = "result-yes" # Error = merah
            
        return render_template('predict_view.html', 
                               features=features, 
                               prediction=prediction_data)

    else: # Jika Method GET (Baru buka halaman)
        # Generate nilai random/default untuk mengisi form otomatis (Testing)
        features = generate_random_features()
        return render_template('predict_view.html', 
                               features=features, 
                               prediction=prediction_data) # prediction masih kosong

if __name__ == '__main__':
    # Port configuration untuk Railway / Local
    port = int(os.environ.get("PORT", 8000))
    app.run(host='0.0.0.0', port=port, debug=True)
import os
import joblib
import mlflow
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

TOP_FEATURES_LIST = [
    'Online boarding',
    'Inflight wifi service',
    'Class',
    'Type of Travel',
    'Inflight entertainment',
    'Seat comfort',
    'Leg room service',
    'On-board service',
    'Flight Distance',
    'Customer Type'
]

def get_model():
    """
    Fungsi opsional: Mengambil model dari DagsHub jika ingin update dari cloud.
    """
    print("Mencoba mengambil model Airline dari MLflow/DagsHub...")
    
    uri_artifacts = "https://dagshub.com/rimbajati/MLFlow-Attrition.mlflow" 
    model_uri = "models:/airline_satisfaction_rf/Latest" 

    try:
        mlflow.set_tracking_uri(uri_artifacts)
        os.environ['MLFLOW_TRACKING_USERNAME'] = os.getenv('MLFLOW_TRACKING_USERNAME')
        os.environ['MLFLOW_TRACKING_PASSWORD'] = os.getenv('MLFLOW_TRACKING_PASSWORD')
        
        local_model_path = "model_airline.pkl" 
        
        print(f"Memuat model dari {model_uri}...")
        model = mlflow.sklearn.load_model(model_uri=model_uri)
        
        print(f"Menyimpan model ke {local_model_path}...")
        joblib.dump(model, local_model_path) 

        print(f" Sukses! Model tersimpan di {local_model_path}")
        return local_model_path

    except Exception as e:
        print(f" Gagal mengambil dari Cloud: {e}")
        return None

def load_model():
    """
    Memuat model lokal (model_airline.pkl) untuk dipakai prediksi.
    """
    MODEL_PATH = "model_airline.pkl" 
    
    print(f" Memuat model dari: {MODEL_PATH}...")
    try:
        model = joblib.load(MODEL_PATH)
        print(" Model berhasil dimuat ke aplikasi.")
        return model
    except FileNotFoundError:
        print(f" Error: File {MODEL_PATH} tidak ditemukan.")
        print("Pastikan Anda sudah menjalankan 'python modeling.py' atau 'python model_util.py' dulu.")
        return None
    except Exception as e:
        print(f" Error saat memuat model: {e}")
        return None

def set_features():
    """
    Mengembalikan daftar nama fitur yang diharapkan oleh model.
    Dipanggil oleh app.py untuk mengambil input dari form.
    """
    return TOP_FEATURES_LIST

def generate_random_features():
    """
    Membuat data dummy (default) untuk mengisi form otomatis saat testing.
    Nilai disesuaikan dengan range data Airline (0-5, jarak km, dll).
    """
    defaults_all = {
        'Online boarding': 3,         # Skala 0-5
        'Inflight wifi service': 4,   # Skala 0-5
        'Class': 0,                   # 0:Business, 1:Eco, 2:Eco Plus
        'Type of Travel': 0,          # 0:Business, 1:Personal
        'Inflight entertainment': 4,  # Skala 0-5
        'Seat comfort': 4,            # Skala 0-5
        'Leg room service': 3,        # Skala 0-5
        'On-board service': 4,        # Skala 0-5
        'Flight Distance': 1500,      # Jarak dalam km
        'Customer Type': 0            # 0:Loyal, 1:Disloyal
    }
    
    top_defaults = {key: defaults_all[key] for key in TOP_FEATURES_LIST if key in defaults_all}
    return top_defaults

if __name__ == "__main__":
    get_model()
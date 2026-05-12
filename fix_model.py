import pandas as pd
import numpy as np
import joblib, os
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

d = load_breast_cancer()

# 1. Verificar modelo existente
print("=" * 50)
print("DIAGNOSTICO DEL MODELO")
print("=" * 50)
mp = "modelo_guardado/mejor_modelo.pkl"
sp = "modelo_guardado/scaler.pkl"

if os.path.exists(mp):
    m_old = joblib.load(mp)
    sc_old = joblib.load(sp)
    print(f"Clases en modelo: {m_old.classes_}")
    x_mal = d.data[np.where(d.target == 0)[0][0]].reshape(1,-1)
    pred = m_old.predict(sc_old.transform(x_mal))[0]
    print(f"Muestra MALIGNA real -> modelo predice clase: {pred}")
    print(f"  -> Si predice 0 = BUG (labels invertidos)")
    print(f"  -> Si predice 1 = CORRECTO")
else:
    print("No existe modelo guardado.")

# 2. Crear modelo CORRECTO desde cero
print("\nRe-entrenando modelo con etiquetas correctas...")
sc = StandardScaler()
X_scaled = sc.fit_transform(d.data)
y_fixed = 1 - d.target   # flip: ahora 1=maligno, 0=benigno
m = LogisticRegression(max_iter=1000, class_weight="balanced")
m.fit(X_scaled, y_fixed)

os.makedirs("modelo_guardado", exist_ok=True)
joblib.dump(m, mp)
joblib.dump(sc, sp)
print(f"Modelo guardado. Clases: {m.classes_}  (0=benigno, 1=maligno)")

# 3. Verificacion
print("\nVERIFICACION:")
mal_idx = np.where(d.target == 0)[0][:4]   # 4 malignos
ben_idx = np.where(d.target == 1)[0][:1]   # 1 benigno
idx = np.concatenate([mal_idx, ben_idx])

X_test  = d.data[idx]
y_true  = ["MALIGNO" if d.target[i]==0 else "BENIGNO" for i in idx]
preds   = m.predict(sc.transform(X_test))
y_pred  = ["MALIGNO" if p==1 else "BENIGNO" for p in preds]

print(f"{'#':<4} {'Real':<10} {'Predicho':<10} {'OK?'}")
print("-" * 35)
for i, (real, pred) in enumerate(zip(y_true, y_pred)):
    ok = "OK" if real == pred else "BUG"
    print(f"{i+1:<4} {real:<10} {pred:<10} {ok}")

# 4. Generar CSV de prueba CORRECTO
print("\nGenerando CSV de prueba...")
df_test = pd.DataFrame(d.data[idx], columns=d.feature_names)
df_test.insert(0, "diagnosis_real", y_true)
df_test.to_csv("test_5_pacientes.csv", index=False)
print("CSV guardado: test_5_pacientes.csv")
print("\nListo!")

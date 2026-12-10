# Predykcja ryzyka udaru mózgu (Stroke Prediction)

Projekt z zakresu uczenia maszynowego (Machine Learning), którego celem jest klasyfikacja ryzyka wystąpienia udaru mózgu na podstawie danych demograficznych i medycznych pacjentów. Główny nacisk położono na dobór hiperparametrów drzewa decyzyjnego (kroswalidacja) oraz rozwiązanie problemu silnego niezbalansowania klas w danych medycznych.

## Wykorzystane technologie
* **Język:** Python
* **Przetwarzanie danych:** Pandas, NumPy
* **Uczenie maszynowe:** Scikit-learn, Imbalanced-learn (`RandomOverSampler`)
* **Wizualizacja:** Matplotlib

## Zbiór danych i preprocessing
Projekt wykorzystuje zbiór `healthcare-dataset-stroke-data.csv` (próbka 5000 losowych rekordów, `random_state=42`), zawierający cechy pacjentów (m.in. wiek, płeć, nadciśnienie, choroby serca, średni poziom glukozy, BMI, status palenia) oraz zmienną docelową `stroke` (`0` – brak udaru, `1` – udar).

Etapy przygotowania danych:
1. Usunięcie kolumny identyfikacyjnej `id` oraz weryfikacja duplikatów.
2. Usunięcie rekordów z brakującymi wartościami w kolumnie `bmi`.
3. Kodowanie zmiennych kategorycznych za pomocą One-Hot Encoding (`pd.get_dummies(..., drop_first=True)`).
4. Podział na zbiór treningowy i testowy w proporcji **80/20**.

## Metodologia i wyniki

### 1. Model bazowy i optymalizacja (dane niezbalansowane)
* Wytrenowano bazowe drzewo decyzyjne (`DecisionTreeClassifier`, kryterium: `entropy`, `max_depth=5`).
* Przeprowadzono 10-krotną kroswalidację dla głębokości drzewa w zakresie `1–30` w celu wyznaczenia optymalnego parametru `max_depth`.
* **Wniosek:** Mimo wysokiej dokładności ogólnej (~95%), macierz błędów ujawniła, że ze względu na silną dysproporcję klas model w praktyce ignorował klasę mniejszościową (przypadki udaru).

### 2. Balansowanie klas (`RandomOverSampler`) i ponowna optymalizacja
* Na zbiorze treningowym zastosowano nadpróbkowanie (`RandomOverSampler`), wyrównując proporcję klas do **50/50**.
* Ponownie przeprowadzono 10-krotną kroswalidację w celu doboru optymalnej głębokości drzewa.
* Model oceniono na oryginalnym (niezbalansowanym) zbiorze testowym z wykorzystaniem macierzy błędów oraz `classification_report` (Precision, Recall, F1-score).

### 3. Eksperymenty regresyjne
W projekcie porównano również modele regresyjne:
* Drzewo regresyjne (`DecisionTreeRegressor`),
* Las losowy (`RandomForestRegressor`),
* Wzmocnienie gradientowe (`GradientBoostingRegressor`).

## Wybrane wizualizacje

### Optymalizacja głębokości drzewa i macierz błędów (przed zbalansowaniem)
![Kroswalidacja przed zbalansowaniem](Images/01_cv_depth_unbalanced.png)
![Macierz błędów przed zbalansowaniem](Images/03_confusion_matrix_unbalanced.png)

### Optymalizacja głębokości drzewa i macierz błędów (po zbalansowaniu)
![Kroswalidacja po zbalansowaniu](Images/04_cv_depth_balanced.png)
![Macierz błędów po zbalansowaniu](Images/06_confusion_matrix_balanced.png)

## Struktura repozytorium
```text
├── Images/                              # Wygenerowane wykresy i macierze błędów
├── healthcare-dataset-stroke-data.csv   # Zbiór danych
├── stroke_prediction.ipynb              # Główny notebook z analizą i modelowaniem
├── Requirements.txt                     # Lista wymaganych bibliotek
├── .gitignore                           # Pliki ignorowane przez Git
└── README.md                            # Dokumentacja projektu

# Welcome to the Project! Complete Handover & Beginner-Friendly Guide
**Project Title:** Assam Flood Prediction System using Machine Learning  
**Target:** Predict floods 24 hours in advance ($t+1$) for all 33 districts of Assam.

---

## 1. What is this project about? (The Simple 1-Minute Pitch)

Every year during the monsoon season (June to September), the state of **Assam** in Northeast India suffers from massive, destructive floods caused by the **Brahmaputra River** and its tributaries. Millions of people lose their homes, crops are destroyed, and wildlife drowns.

Our goal was to build an AI/Machine Learning system that can answer one critical question every single day:
> *"Looking at today's satellite weather, river volume, and soil conditions across Assam, **will a specific district flood tomorrow?**"*

---

## 2. The Golden Rule of this Project: The Two Different Models

When predicting floods, you quickly realize there are two completely different problems:

### Model 1: The Progression Tracker ("Is the flood continuing?")
* **Scenario:** A district is already flooded today. Will it stay flooded tomorrow?
* **Why it's easy:** Floods last several days. If a village is under 4 feet of water today, there is a 90%+ chance it will still be flooded tomorrow. 
* **Our result:** Model 1 achieved **98.07% accuracy** and caught **96.65% of floods**. It is doing great, so we didn't need to spend much time fixing it.

### Model 2: The New Flood Onset Detector ("Will a BRAND-NEW flood start tomorrow?")
* **Scenario:** Today is a **sunny, completely dry day**. Suddenly, tomorrow, a flood hits the district. Can the AI catch this before it happens?
* **Why it's extremely hard:** Out of ~57,000 dry days in our historical test set, a brand new flood starts on only **518 days** (less than 1% of the time!). 
* **This became the heart of our entire project.** All our experiments focused on improving Model 2.

---

## 3. The "Trap" You Must Understand: The Accuracy Paradox

When you show this project to professors, examiners, or friends, the first thing people look at is **"Overall Accuracy"**. **Be very careful here!**

Look at this simple math:
* In our test dataset of dry days, **99.09% of days are dry** and **0.91% of days have a new flood**.
* If an idiot built a "Dummy AI" that always predicts *"No Flood"* every single day without even looking at the weather:
  * That idiot's AI would have **99.09% Accuracy**!
  * But it would catch **0 floods** and let 518 natural disasters kill people with zero warning.
* **Our Model 2 has an accuracy of around 74% to 84%.**
  * Why does it look lower? Because our AI is brave enough to raise the alarm! It catches **60% to 75% of real flood disasters**.
  * By catching real floods, it inevitably creates some false alarms on dry days.
  * **Lesson for your case study:** Never judge a disaster model by raw overall accuracy alone. Look at **Recall** (how many real floods it caught) and **False Alarm Rate**!

---

## 4. Where Did We Get the Data? (The 3 Ingredients)

We didn't just guess; we combined 3 massive datasets spanning **57 years (1967 to 2023)**:

1. **The Ground Truth Disaster History (IIT Delhi Flood Inventory v3):**
   * A historical record telling us exactly which district flooded on which date over the last 57 years.
2. **The Satellite Weather & Physics Data (Copernicus ERA5-Land from Europe):**
   * Gridded satellite reanalysis giving us: daily rainfall, 4 different layers of soil moisture (from surface dirt down to deep underground aquifers), high-altitude snowmelt, surface runoff, and temperature.
3. **The River Water Telemetry (Government of India, CWC / India-WRIS):**
   * Real ultrasonic ground sensors sitting directly inside the river measuring actual water level height in meters.

---

## 5. Major Concerns We Faced & How We Solved Them

As you write the case study, this will be your best story. Here are the real-world obstacles we hit and how we fixed them:

### Concern 1: "District names kept changing over 57 years"
* **The Problem:** In 1967, Assam had only ~10 districts. Over time, districts split into smaller ones, reaching 33 districts today. Also, the historical files had terrible spelling errors (e.g., `marigaon`, `silchar`, `north cachar hills`).
* **Our Solution:** We wrote an automated dictionary (`DISTRICT_NAME_ALIASES` in `src/config.py`) that corrected every misspelled name and mapped all old sub-regions onto the modern **33 official Census districts**.

### Concern 2: "Where does the water actually come from?"
* **The Problem:** People think rain in Guwahati causes Guwahati to flood. That's false! More than 50% of Assam's water comes from **outside the state**—rain and melting Himalayan snow in **Bhutan, Tibet, and Arunachal Pradesh**.
* **Our Solution:** We built a **Tributary Sub-Basin Routing System**:
  * We grouped border districts into river catchments (e.g., Subansiri from Arunachal, Manas from Bhutan).
  * We created features like `tributary_inflow_cum7` (the 7-day cumulative water surge entering through that river mouth).
  * We created a river graph where each district checks: *"Did my upstream river neighbor flood yesterday?"*

### Concern 3: "The AI was memorizing the calendar instead of physics"
* **The Problem:** Early on, the model noticed that floods only happen in summer. So it started cheating: it looked at the date instead of the rain. If it was July, it guessed "Flood!"; if it was December, it guessed "Dry!".
* **Our Solution:** We removed the calendar date features (`sin_doy`, `cos_doy`) and stripped out irrelevant weather noise (like wind speed and air pressure), forcing the model to look strictly at **29 physical hydrological features** (soil saturation, river water stage proxy, and rainfall volume).

---

## 6. The 6 Experiments We Ran (The Storyline of the Project)

To improve new flood detection and cut down false alarms, we tried 6 distinct experiments:

```
┌────────────────────────────────────────────────────────────────────────┐
│                        THE EXPERIMENTAL JOURNEY                        │
├─────────────┬─────────────────────────────────┬────────────────────────┤
│ Experiment  │ What We Changed                 │ What Happened?         │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Baseline    │ Kitchen-sink: all 50+ features, │ Caught 56.8% floods.   │
│             │ full 12 months of the year.     │ 9,046 false alarms.    │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 1       │ Filtered down to April–October  │ Removed 25,000 dry     │
│             │ (Monsoon only).                 │ winter days.           │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 2       │ Cut down to the TOP 29 physical │ Caught 62.4% of floods │
│             │ hydrological features.          │ (+29 extra floods!).   │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 3       │ Top 29 features + Monsoon only. │ Clean physical model.  │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 4       │ "Hard Negative Mining": Heavily │ Slashed false alarms   │
│             │ penalized false alarms on days  │ by 84%! (Only 1,438    │
│             │ with heavy rain but no flood.   │ false alarms left).    │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 5       │ 3-Way Ensemble: Blended LightGBM│ HIGHEST flood catch:   │
│             │ + CatBoost + XGBoost together.  │ Caught 74.0% of all    │
│             │                                 │ new floods!            │
├─────────────┼─────────────────────────────────┼────────────────────────┤
│ Exp 6       │ Added REAL River Water Level    │ Slashed false alarms   │
│             │ Gauge telemetry from India-WRIS │ by 10.6% and boosted   │
│             │ (Central Water Commission).     │ accuracy by +10.28%!   │
└─────────────┴─────────────────────────────────┴────────────────────────┘
```

---

## 7. Why We Use an Operating Threshold of 35% (Not 50%)

Standard AI uses a 50% cut-off: if probability > 0.50, say "Flood", else "No Flood".

In disaster prediction, **50% is too strict**:
* At 50%, the AI is too scared of making a mistake, so it **misses over half of all floods** (catches only 43.8%).
* At **35%**, the AI catches **57% to 74% of floods**, while still correctly clearing 84% of dry days.

### The Real-World Action Tiers (How Authorities Use It):
* **Probability < 10% (Green):** Normal safe day.
* **Probability 10% – 35% (Yellow Watch):** Alert disaster rescue teams to prep boats and medical kits.
* **Probability 35% – 50% (Orange Warning):** Clear city drains and alert low-lying village leaders.
* **Probability > 50% (Red Emergency):** High-confidence evacuation of riverbanks.

---

## 8. Where Everything is Saved in the Codebase

Here is your map of the project folders:

* **`show_evaluation.py`:** Run `python show_evaluation.py` to see the full benchmark table, confusion matrix, top features, and a live demo on screen!
* **`experiments/`:**
  * `experiments/base/`: The original baseline models.
  * `experiments/exp1_monsoon_only/`: Monsoon season code.
  * `experiments/exp2_selected_features_full_year/`: 29 selected features code.
  * `experiments/exp3_selected_features_monsoon/`: Clean monsoon code.
  * `experiments/exp4_cost_sensitive_fpr_penalty/`: False alarm reduction code.
  * `experiments/exp5_multimodel_stacking_monsoon/`: 3-way ensemble code.
  * `experiments/exp6_ground_gauge_telemetry/`: Real river gauge fusion code.
  * `experiments/compare_all_experiments.py`: Run `python experiments/compare_all_experiments.py` to print the master comparison table.
* **`reports/`:**
  * `reports/ASSAM_FLOOD_ML_CASE_STUDY.md`: The deep, academic case study document.
  * `reports/DATA_PREPARATION_TECHNICAL_MANUAL.md`: Full details on how the data was cleaned and built.

---

## 9. Final Advice for Writing Your Case Study

When writing your report or presenting to faculty:
1. **Be honest about false alarms:** Every global system (including Google Flood Hub and the European Union's GloFAS) has a 30% to 50% false alarm rate. Catching 70%+ of new floods with satellite data is an impressive achievement.
2. **Emphasize the physical hydrology:** Mention that we didn't just throw raw numbers at a model—we modeled river adjacency, Bhutan/Tibet snowmelt lags, and multi-layer soil saturation.
3. **Highlight Experiment 6:** Showing that real CWC ultrasonic river gauges cut false alarms by 10% proves that ground data + AI is the future of flood forecasting.

Good luck! You have an incredible, complete, working project in your hands.

# Instrukcja Uruchomienia i Automatycznej Aktualizacji na Androidzie (0 zł)

Aplikacja **PlusLiga · Stage 3 (Wersja 1: OLED Night Stadium)** działa **24/7 za 0 zł (bez usypiania i bez włączonego PC)** jako darmowy **Hugging Face Static Space PWA**:

👉 **https://stopiszon-plusliga-predictor.static.hf.space**

---

## 1. Instalacja na telefonie z Androidem
- **Chrome na Androidzie (10 s):** otwórz `https://stopiszon-plusliga-predictor.static.hf.space` → tapnij **„Zainstaluj aplikację”** (pełny ekran, ikona na pulpicie, tryb offline, automatyczne aktualizacje OTA).
- **Plik `.apk`:** wklej `https://stopiszon-plusliga-predictor.static.hf.space` na `https://www.pwabuilder.com` → **Start** → **Package for Stores** → **Android** → **Generate Package** → pobierz `.apk` i zainstaluj na telefonie.

---

## 2. Jedno-komendowa aktualizacja po kolejce (z PC)
Skrypt automatycznie pobiera zakończone mecze z `plusliga.pl` (ignoruje mecze w trakcie np. `1:0`, wykrywa walkowery `25:0` i przełożenia), przelicza Glicko-2 + `1C` + Skuteczność Live (`~0.6 s`), zapisuje backup do prywatnego HF Dataset `Stopiszon/plusliga-live-data` i aktualizuje aplikację na telefonie:

```powershell
Set-Location "C:\Users\Cinek\.gemini\antigravity\scratch\volleyball-predictor"
.\.venv\Scripts\python.exe deploy\sync_plusliga_live.py --space-repo Stopiszon/plusliga-predictor --dataset-repo Stopiszon/plusliga-live-data
```
*(Jeśli wcześniej zapisałeś token raz w zmiennej środowiskowej `HF_TOKEN`, komenda uruchomi się w pełni bezobsługowo; w przeciwnym razie dodaj `--token hf_...`.)*

---

## 3. W 100% automatyczna codzienna aktualizacja bez PC (Darmowy GitHub Actions, cron 23:30)
Gotowy plik workflow znajduje się w `.github/workflows/daily_plusliga_sync.yml`. Aby włączyć codzienny automat (0 zł, działa przy wyłączonym komputerze):
1. Utwórz darmowe **prywatne** repozytorium na GitHubie (np. `Stopiszon/volleyball-predictor`) i wrzuć zawartość tego katalogu (`.gitignore` automatycznie wyklucza `.venv/` i 794 MB archiwalnych JSONL — repo zajmuje tylko ~12 MB).
2. W ustawieniach repozytorium na GitHubie wejdź w **Settings → Secrets and variables → Actions → New repository secret**:
   - Name: `HF_TOKEN`
   - Value: Twój token Hugging Face (`hf_...` z uprawnieniem *Write*)
3. Gotowe! Codziennie o **23:30 czasu polskiego** (oraz ręcznie przyciskiem **Actions → Daily PlusLiga Auto-Sync → Run workflow**) GitHub pobierze nowe wyniki z `plusliga.pl`, zaktualizuje Glicko-2, prognozy `1C` oraz Skuteczność i opublikuje świeżą wersję na **https://stopiszon-plusliga-predictor.static.hf.space**.

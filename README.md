<!-- README.md -->

\# KHL Predictor — бесплатный деплой (Streamlit Community Cloud)



1\. Создай репозиторий на GitHub и запушь проект. В репозиторий должны попасть

&#x20;  `app.py`, `scripts/`, `requirements.txt`, `.streamlit/config.toml`,

&#x20;  `data/processed/`, `data/features/`, `models/`. `data/raw/` не коммить (большой).

2\. Зайди на share.streamlit.io → New app → выбери репозиторий, branch `main`, main file `app.py`.

3\. В Settings → Secrets вставь содержимое `.streamlit/secrets.example.toml` со своим GitHub-токеном

&#x20;  (scope `repo`). Без secrets приложение работает, но ручные коэффициенты будут локальными/эфемерными.

4\. Вкладка Actions → workflow `refresh` → Enable. Он раз в сутки обновляет данные и модели

&#x20;  и коммитит их в репозиторий; Cloud подхватывает изменения автоматически.

5\. Live-лента на Cloud опрашивается внутри приложения (кэш 5 с). Локально можно поднять

&#x20;  отдельный `live.py`, пишущий `data/live.json` — приложение предпочитает его.


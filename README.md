# Segment Studio - פילוח אוטומטי

פרויקט 2 בתוכנית AI Developer: אפליקציית Streamlit לפילוח לקוחות אוטומטי עם K-Means, ומתן שמות לקלאסטרים בעזרת LLM.

## מה האפליקציה עושה

1. **טעינת CSV** - מעלים קובץ ורואים אותו בטבלה.
2. **Elbow** - בוחרים טווח K. לכל K מריצים K-Means, מחשבים WCSS ו-Silhouette ומציגים גרף.
3. **יצירת קלאסטרים** - בוחרים K ומקבלים טבלה של `cluster_id` ו-`count`.
4. **שמות עם LLM** - לכל קלאסטר נבנה סיכום (ממוצעים וערכים שכיחים), וה-LLM מחזיר שם קצר ותיאור.
5. **ייצוא** - הורדת הקובץ המקורי עם עמודה חדשה `cluster_name`, בשם `<original_name>_clustered.csv`.

### בונוסים
- תצוגת Silhouette Score במקום WCSS.
- כפתור "בחירת K אוטומטית": לפי Silhouette נבחר הערך הגבוה ביותר, ולפי WCSS שואלים את ה-LLM.
- הסרת חריגים: שורות שמרחקן מהמרכז גדול מהממוצע + 3 סטיות תקן. בקובץ המיוצא הן מסומנות `Outlier`.

## התקנה והרצה

```bash
pip install -r requirements.txt
streamlit run app.py
```

האפליקציה נפתחת בכתובת `http://localhost:8501`.

את ה-OpenAI API Key מזינים בסרגל הצד, או מגדירים במשתנה הסביבה `OPENAI_API_KEY`.
מודל ברירת המחדל הוא `gpt-4o-mini`.

## קבצים

| קובץ | תיאור |
|---|---|
| `app.py` | קוד האפליקציה |
| `requirements.txt` | ספריות נדרשות |
| `sample_customers.csv` | 300 שורות לדוגמה (`age`, `spend`, `city`, `plan`) |

from pathlib import Path
from flask import Flask,jsonify,render_template,request
from model import load_model
ROOT=Path(__file__).resolve().parent
MODEL_PATH=ROOT/"model"/"translation_model.pt"
app=Flask(__name__); translator=None
@app.get("/")
def home(): return render_template("index.html")
@app.post("/translate")
def translate():
    global translator
    text=((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text: return jsonify(error="Please enter an English sentence."),400
    if not MODEL_PATH.exists(): return jsonify(error="Model is not trained yet. Follow README.md, then restart the app."),503
    try:
        if translator is None: translator=load_model(MODEL_PATH)
        model,sv,tv=translator
        return jsonify(translation=model.translate(text,sv,tv) or "No output. Try a sample sentence.")
    except Exception:
        app.logger.exception("Translation failed")
        return jsonify(error="Translation failed. Check the server console for details."),500
if __name__=="__main__": app.run(debug=True)

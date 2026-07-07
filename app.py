from flask import Flask, render_template, request, jsonify
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import os
import traceback

app = Flask(__name__)

# [수정] 파일 경로 문제를 원천 차단하기 위해 app.py 위치를 기준으로 '절대 경로'를 계산합니다.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'rock_paper_scissors_model.h5')

print(f"🔍 현재 AI 모델을 찾는 절대 경로: {MODEL_PATH}")

# 처음 서버가 켜질 때 무조건 모델을 로드하도록 강제합니다.
try:
    if os.path.exists(MODEL_PATH):
        model = load_model(MODEL_PATH)
        print("🎯 [성공] AI 모델이 메모리에 정상적으로 로드되었습니다!")
    else:
        print(f"❌ [실패] 모델 파일이 없습니다. 경로를 다시 확인하세요: {MODEL_PATH}")
        model = None
except Exception as e:
    # 모델 로드 실패 시 터미널에 정확한 파이썬 에러 로그를 출력합니다.
    print(f"❌ [오류] 모델 파일 로드 중 진짜 에러 발생: {str(e)}")
    traceback.print_exc()
    model = None

LABELS = ['보', '바위', '가위']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    global model
    
    # HTML 데이터 수신 확인
    if 'file' not in request.files:
        return jsonify({'error': 'HTML에서 파일 데이터를 보내지 않았습니다. (name="file" 확인 필요)'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': '선택된 파일이 없습니다.'}), 400

    # [핵심] 만약 모델이 비어있다면, 왜 비어있는지 진짜 파이썬 에러 메시지를 화면에 띄우도록 수정
    if model is None:
        # 이 시점에 다시 로드를 시도해 봅니다.
        try:
            model = load_model(MODEL_PATH)
        except Exception as retry_error:
            return jsonify({
                'error': f"서버 실행 시점에 모델 로드가 실패했습니다. 진짜 원인: {str(retry_error)}"
            }), 500

    try:
        # 이미지 임시 저장 및 전처리
        upload_dir = os.path.join(BASE_DIR, 'uploads')
        if not os.path.exists(upload_dir):
            os.makedirs(upload_dir)
            
        filepath = os.path.join(upload_dir, file.filename)
        file.save(filepath)

        # 이미지 리사이징 (150x150)
        img = image.load_img(filepath, target_size=(150, 150))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array /= 255.0

        # AI 추론
        predictions = model.predict(img_array)
        best_class_idx = np.argmax(predictions[0])
        
        result_prediction = LABELS[best_class_idx]
        result_confidence = f"{predictions[0][best_class_idx] * 100:.2f}%"

        if os.path.exists(filepath):
            os.remove(filepath)

        return jsonify({
            'prediction': result_prediction,
            'confidence': result_confidence
        })

    except Exception as e:
        # 추론 도중 에러가 나면 상세한 에러 트레이스를 리턴합니다.
        error_details = traceback.format_exc()
        return jsonify({'error': f'서버 추론 중 에러 발생: {str(e)}', 'details': error_details}), 500

if __name__ == '__main__':
    # 안전하게 포트를 5001번으로 고정해서 실행합니다.
    app.run(port=5001, debug=True)
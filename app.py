from flask import Flask, render_template, request, redirect, send_file, url_for, flash, session
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
from flask_bcrypt import Bcrypt
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
import pandas as pd
import joblib
import os
import smtplib
import random
from twilio.rest import Client
from dotenv import load_dotenv

# -------------------- Load environment variables --------------------
load_dotenv()
EMAIL_ID = os.getenv("EMAIL_ID")
EMAIL_PWD = os.getenv("EMAIL_PWD")
TWILIO_SID = os.getenv("TWILIO_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_PHONE = os.getenv("TWILIO_PHONE")

# -------------------- App Setup --------------------
app = Flask(__name__)
CORS(app)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.secret_key = 'loan_secret_key'

# -------------------- Database Setup --------------------
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)
bcrypt = Bcrypt(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'

# -------------------- Twilio Client --------------------
twilio_client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)

# -------------------- User Model --------------------
class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    phone = db.Column(db.String(15), nullable=False)
    password = db.Column(db.String(255), nullable=False)

with app.app_context():
    db.create_all()

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# -------------------- ML Model Setup --------------------
current_folder = os.path.dirname(__file__)
models_folder = os.path.join(current_folder, "models")
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

model = joblib.load(os.path.join(models_folder, "loan_model.pkl"))
scaler = joblib.load(os.path.join(models_folder, "scaler.pkl"))
encoders = joblib.load(os.path.join(models_folder, "encoders.pkl"))
defaults = joblib.load(os.path.join(models_folder, "defaults.pkl"))
feature_columns = joblib.load(os.path.join(models_folder, "feature_columns.pkl"))
num_cols = ['ApplicantIncome', 'CoapplicantIncome', 'LoanAmount', 'Loan_Amount_Term', 'Credit_History']

# -------------------- Email OTP Function --------------------
def send_otp(email, otp):
    try:
        with smtplib.SMTP('smtp.gmail.com', 587) as smtp:
            smtp.starttls()
            smtp.login(EMAIL_ID, EMAIL_PWD)
            subject = "Loan System - Password Reset OTP"
            body = f"Your OTP is: {otp}"
            msg = f"Subject: {subject}\n\n{body}"
            smtp.sendmail(EMAIL_ID, email, msg)
            print(f"OTP sent to email: {email}")
    except Exception as e:
        print("Error sending email:", e)

# -------------------- Routes --------------------
@app.route('/')
def home():
    return redirect(url_for('login'))

# ----------- Register -----------
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username'].strip()
        email = request.form['email'].strip()
        phone = request.form['phone'].strip()
        password = bcrypt.generate_password_hash(request.form['password']).decode('utf-8')

        if User.query.filter_by(username=username).first():
            flash("Username already exists!", "danger")
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash("Email already registered!", "danger")
            return redirect(url_for('register'))

        user = User(username=username, email=email, phone=phone, password=password)
        db.session.add(user)
        db.session.commit()
        flash("Registration successful! Please login.", "success")
        return redirect(url_for('login'))
    return render_template('register.html')

# ----------- Login -----------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username'].strip()
        password = request.form['password']
        user = User.query.filter_by(username=username).first()
        if user and bcrypt.check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid username or password!", "danger")
    return render_template('login.html')

# ----------- Logout -----------
@app.route('/logout')
@login_required
def logout():
    logout_user()
    flash("You have been logged out!", "info")
    return redirect(url_for('login'))

# ----------- Forgot Password & OTP -----------
@app.route('/forgot', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        identifier = request.form['identifier'].strip()  # email or phone
        user = User.query.filter((User.email==identifier) | (User.phone==identifier)).first()
        if not user:
            flash("User not found!", "danger")
            return redirect(url_for('forgot_password'))

        otp = str(random.randint(100000, 999999))

        # Send OTP via email or SMS
        if '@' in identifier:
            send_otp(user.email, otp)
        else:
            try:
                twilio_client.messages.create(
                    body=f"Your OTP for Loan Predictor is: {otp}",
                    from_=TWILIO_PHONE,
                    to=user.phone
                )
                print(f"OTP sent to phone: {user.phone}")
            except Exception as e:
                print("Error sending SMS:", e)
                flash("Failed to send OTP to phone", "danger")
                return redirect(url_for('forgot_password'))

        session['reset_user_id'] = user.id
        session['otp'] = otp
        flash("OTP sent! Check your email or phone.", "info")
        return redirect(url_for('verify_otp'))
    return render_template('forgot_password.html')

# ----------- Verify OTP -----------
@app.route('/verify_otp', methods=['GET', 'POST'])
def verify_otp():
    if request.method == 'POST':
        entered_otp = request.form['otp']
        new_password = request.form['new_password']
        user = User.query.get(session.get('reset_user_id'))

        if user and entered_otp == session.get('otp'):
            user.password = bcrypt.generate_password_hash(new_password).decode('utf-8')
            db.session.commit()
            session.pop('otp', None)
            session.pop('reset_user_id', None)
            flash("Password reset successful!", "success")
            return redirect(url_for('login'))
        else:
            flash("Invalid OTP!", "danger")
    return render_template('verify_otp.html')

# ----------- Dashboard -----------
@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('dashboard.html', user=current_user.username)

# ----------- Excel Maker -----------
@app.route('/excel_maker', methods=['GET', 'POST'])
@login_required
def excel_maker():
    username = current_user.username
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{username}_loans.xlsx")

    if request.method == 'POST':
        data = {k: request.form.get(k, '') for k in [
            "Loan_ID","Gender","Married","Dependents","Education","Self_Employed",
            "ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term",
            "Credit_History","Property_Area","Loan_Status"
        ]}
        for field in ["ApplicantIncome","CoapplicantIncome","LoanAmount","Loan_Amount_Term","Credit_History"]:
            try: data[field] = float(data[field])
            except: data[field] = 0

        if os.path.exists(filepath):
            df = pd.read_excel(filepath)
            df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)
        else:
            df = pd.DataFrame([data])
        df.to_excel(filepath, index=False)
        flash("✅ Data saved! You can add more or download.", "success")
        return redirect(url_for('excel_maker'))

    return render_template('excel_maker.html')

# ----------- Download Excel -----------
@app.route('/download_excel')
@login_required
def download_excel():
    username = current_user.username
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{username}_loans.xlsx")
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    flash("❌ No Excel file found!", "danger")
    return redirect(url_for('excel_maker'))

# ----------- Loan Predictor -----------
@app.route('/loan_predictor')
@login_required
def loan_predictor():
    return render_template('loan_predictor.html', user=current_user.username)

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    try:
        data = request.get_json()
        new_df = pd.DataFrame([data])
        for col, mapping in encoders.items():
            new_df[col] = new_df[col].map(lambda x: mapping.get(x, defaults[col])) if col in new_df.columns else defaults[col]
        for col in num_cols:
            if col not in new_df.columns: new_df[col] = 0
        new_df = new_df[feature_columns]
        new_df[num_cols] = scaler.transform(new_df[num_cols])
        prediction = model.predict(new_df)[0]
        return "✅ Loan Approved" if prediction == 1 else "❌ Loan Rejected"
    except Exception as e:
        print("Error predicting:", e)
        return "Error predicting. Please try again.", 500

# ----------- CSV Prediction -----------
@app.route('/predict_csv', methods=['POST'])
@login_required
def predict_csv():
    if 'file' not in request.files:
        flash("No file uploaded!", "danger")
        return redirect(url_for('loan_predictor'))
    file = request.files['file']
    if file.filename == '':
        flash("No file selected!", "danger")
        return redirect(url_for('loan_predictor'))

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{current_user.username}_{filename}")
    file.save(filepath)

    df = pd.read_csv(filepath)
    for col, mapping in encoders.items():
        df[col] = df[col].map(lambda x: mapping.get(x, defaults[col])) if col in df.columns else defaults[col]
    for col in num_cols:
        if col not in df.columns: df[col] = 0
    df = df[feature_columns]
    df[num_cols] = scaler.transform(df[num_cols])
    df['Loan_Prediction'] = model.predict(df)
    df['Loan_Prediction'] = df['Loan_Prediction'].map({1:'Approved',0:'Rejected'})
    output_file = os.path.join(app.config['UPLOAD_FOLDER'], f"{current_user.username}_predicted_loans.csv")
    df.to_csv(output_file, index=False)
    return send_file(output_file, as_attachment=True)

# -------------------- Run App --------------------
if __name__ == "__main__":
    app.run(debug=True)

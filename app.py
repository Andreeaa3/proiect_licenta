from flask import Flask, render_template,request, redirect, url_for, flash
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.utils import secure_filename
import os
import torch
import torch.nn as nn
from  torchvision import models, transforms
from PIL import Image
from sqlalchemy import func
from flask_bcrypt import Bcrypt

app = Flask(__name__)

#calea pt stocarea pozelor, functioneal pe orice sistem de operare
UPLOAD_FOLDER = os.path.join('static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER #introducerea caii 

#daca nu exista fisierul de upload il creeaza
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

#conexiunea la baza de date
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False #dezactivare sistem urmarire modificari
app.config['SECRET_KEY'] = 'secret_key' #cheie secreta pt decriptare

bcrypt = Bcrypt(app) #activare utilitar criptare

db = SQLAlchemy(app) #legatura intre cod si baza de date

login_manager = LoginManager(app) #gestionare logare
login_manager.login_view = 'login' #pagina logare

#tabelul user
class User(db.Model, UserMixin): #usermixin pachet functii de baza pt login
    id = db.Column(db.Integer, primary_key = True)
    username = db.Column(db.String(50), unique = True, nullable = False)
    email = db.Column(db.String(120), unique = True, nullable = False)
    password = db.Column(db.String(200), nullable = False)
    first_name = db.Column(db.String(20), nullable = False)
    last_name = db.Column(db.String(20), nullable =False)
    age = db.Column(db.Integer, nullable = False)
    date_created = db.Column(db.DateTime, default = db.func.current_timestamp())


    #creare legatura intre user si predictii
    predictions = db.relationship('Prediction', backref='user', lazy=True)

#pt a determina utilizatorul curent
@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id)) #cautare id in db

#tabelul de predictii
class Prediction(db.Model):
    id = db.Column(db.Integer, primary_key = True)
    image_file = db.Column(db.String(100), nullable =False)
    result = db.Column(db.String(20), nullable = False)
    confidence = db.Column(db.Float, nullable = False)
    date_analyzed = db.Column(db.DateTime, default = db.func.current_timestamp())

    #legatura cu tabelul user
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable = False) 


class_names = ['Bird-Drop', 'Clean', 'Dusty', 'Electrical-Damage', 'Physical-Damage', 'Snow-Covered']

#reconstruire structura resnet18
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features,6) 

#incarcare ponderi salvate 
model.load_state_dict(torch.load('resnet_best.pth', map_location=torch.device('cpu')))
model.eval()

model_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224), #reteaua accepta imagini de 224x224
    transforms.ToTensor(),  
    transforms.Normalize([0.485, 0.456, 0.406],[0.229, 0.224, 0.225]) #normalizare cu valori standard
])


#pagina de baza
@app.route('/')
def index():
    return render_template('index.html')

#pagina de creare cont
@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
       
        #verificare daca username e deja folosit
        existing_user = User.query.filter_by(username=username).first()
        
        if existing_user:
           flash('Username already exists. Please choose a different one.', 'danger')
           return redirect(url_for('register'))
    
        #verificare daca email e deja folosit
        existing_email = User.query.filter_by(email=email).first()
        
        if existing_email:
            flash('Email already exists. Please choose a different one.', 'danger')
            return redirect(url_for('register'))
        
        #daca email si username corecte
        userpassword = request.form.get('password')

        #securizare parola prin hashing
        hashed_password = bcrypt.generate_password_hash(userpassword).decode('utf-8')

        #creare obiect user
        new_user = User(
            username = request.form.get('username'),
            email = request.form.get('email'),
            password = hashed_password,
            first_name = request.form.get('first_name'),
            last_name = request.form.get('last_name'),
            age = request.form.get('age')
        )

        #salvarein db
        try:
            db.session.add(new_user)
            db.session.commit()

            flash('Account created successfully! Please log in.', 'success')
            return redirect(url_for('login'))
        
        except Exception as e:
            db.session.rollback()

            flash('Error creating account. Please try again.', 'danger')
            return redirect(url_for('register'))

    #daca e get, doar afiseaza pagina
    return render_template('register.html')


#pagina de login
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        userpassword = request.form['password']

        user = User.query.filter_by(username=username).first()

        #verificare parola folosind bcrypt.check_password_hash
        if user and bcrypt.check_password_hash(user.password, userpassword):
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password!', 'danger')
            return redirect(url_for('login'))

    return render_template('login.html')

#pagina dashboard
@app.route('/dashboard')
@login_required
def dashboard():
    #obtinere nr analize
    total_scans = Prediction.query.filter_by(user_id=current_user.id).count()

    #cele mai recente 3 analize
    recent_history = Prediction.query.filter_by(user_id=current_user.id).order_by(Prediction.date_analyzed.desc()).limit(3).all()

    return render_template('dashboard.html', 
                           name = current_user.first_name, 
                           total_scans=total_scans, 
                           recent_history=recent_history)

#logout
@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

#pagina analiza
@app.route('/analyze', methods=['POST'])
@login_required
def analyze():
    #daca  nu avem fisier valid
    if 'solar_image' not in request.files:
        return "No file part"
    
    file =request.files['solar_image'] #extragere fissier incarcat
    if file.filename == '':
        return "No selected file"
    
    if file:
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename) #calea de salvare
        file.save(file_path)

        #logica de predictie
        image = Image.open(file_path).convert('RGB') #deschidere imagine
        image_tensor = model_transforms(image).unsqueeze(0) #aplicare transformari resize, crop, normalizare si adaugare dimensiune batch

        with torch.no_grad(): #fara calcul gradienti
            outputs = model(image_tensor) #predictie bruta
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0) #transformare valori in probabilitati
            confidence, predicted_class = torch.max(probabilities, 0) #alegere clasa castigatoare

            result_label = class_names[predicted_class.item()] #alegere nume pt indexul potrivit

            confidence_score = confidence.item() *100 #calcul procent acuratete

        #salvare date in baza de date
        new_prediction = Prediction(
            image_file = filename,
            result = result_label,
            confidence = round(confidence_score, 2),
            user_id = current_user.id
        )

        db.session.add(new_prediction)
        db.session.commit()

        #redirectionare catre pagina de rezultat
        return render_template('results.html',
                                 result=result_label,
                                 confidence=round(confidence_score, 2),
                                 image_file=filename)
    
#pagina de istoric
@app.route('/history')
@login_required
def history():
    user_predictions = Prediction.query.filter_by(user_id= current_user.id).order_by(Prediction.date_analyzed.desc()).all()
    return render_template('history.html', predictions=user_predictions)


#stergere predictie, ruta dinamica in fct de id
@app.route('/delete_prediction/<int:prediction_id>', methods=['POST'])
@login_required
def delete_prediction(prediction_id):
    prediction =Prediction.query.filter_by(id=prediction_id, user_id=current_user.id).first_or_404()

    try:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], prediction.image_file)#reconstruire cale catre poza
        if os.path.exists(file_path):
            os.remove(file_path) #stergere imagine

        db.session.delete(prediction) #stergere in db
        db.session.commit()

    except Exception as e:
        db.session.rollback()
        flash('Error deleting prediction. Please try again.', 'danger')
    
    return redirect(url_for('history'))

#pagina statistici
@app.route('/statistics')
@login_required
def statistics():
    #nr total predictii
    total_scans = Prediction.query.filter_by(user_id=current_user.id).count()

    #grupare rezultate categorii
    gropued_results = db.session.query(Prediction.result, func.count(Prediction.result)).filter(Prediction.user_id == current_user.id).group_by(Prediction.result).all()

    #convertire date in dictionar
    labels = [row[0] for row in gropued_results]
    values = [row[1] for row in gropued_results]

    return render_template('statistics.html',
                           total_scans=total_scans,
                           labels=labels,
                            values=values)

#pagina profil
@app.route('/profile')
@login_required
def profile():
    return render_template('profile.html')

#pagina editare profil
@app.route('/edit_profile', methods=['GET', 'POST'])
@login_required
def edit_profile():
    if request.method == 'POST':

        #preluare date noi din formular
        new_email = request.form.get('email')
        new_first_name = request.form.get( 'first_name')
        new_last_name = request.form.get('last_name')
        new_age = request.form.get('age')

        #se verifica ca emailul nu e deja utilizat
        email_check = User.query.filter(User.email == new_email, User.id != current_user.id).first()
        
        if email_check:
            flash('This email is already in use by another account.', 'danger')
            return redirect(url_for('edit_profile'))
        

        #actualizare
        try:
            current_user.email = new_email
            current_user.first_name= new_first_name
            current_user.last_name = new_last_name
            current_user.age = new_age
            
            #salvare
            db.session.commit()

            flash('Profile updated successfully!', 'success')
            return redirect(url_for('profile'))
        
        except Exception as e:
            db.session.rollback()
            print(f"Error updating profile: {e}")

            flash('An unexpected error occurred. Please try again.', 'danger')
            return redirect(url_for('edit_profile'))

    return render_template('edit_profile.html')



if __name__ == '__main__':
    with app.app_context():
        db.create_all()   #creeaza tabelele daca nu exista

    app.run(port=800, debug=True) #porneste serverul pe portul 800



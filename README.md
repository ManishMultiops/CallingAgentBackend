# Calling Agent System

A comprehensive calling agent system with React frontend and Django backend, featuring automated calling, transcription, and analytics.

## Features

- **User Authentication**: Login/Register system with JWT tokens
- **Dashboard**: Analytics and performance metrics with charts
- **Data Management**: CSV upload and lead management
- **Automated Calling**: Integration with Twilio for automated calls
- **Transcription**: AI-powered call transcription using Whisper
- **Analytics**: Real-time call analytics and conversion tracking

## Tech Stack

### Backend
- Django 4.2.7
- Django REST Framework
- PostgreSQL (optional, SQLite by default)
- Celery for background tasks
- Redis for task queue
- Twilio for calling
- OpenAI for AI analysis
- Whisper for transcription

### Frontend
- React 18
- Material-UI
- React Router
- Recharts for analytics
- Axios for API calls

## Setup Instructions

### Prerequisites
- Python 3.9+
- Node.js 16+
- Redis (for Celery)
- Twilio account
- OpenAI API key

### Backend Setup

1. **Create virtual environment and install dependencies:**
```bash
cd /Users/manishmultiops/Desktop/Multiops\ Working\ Directory/CallingAgent
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. **Set up environment variables:**
Create a `.env` file in the project root with:
```
SECRET_KEY=your-secret-key
DEBUG=True
TWILIO_ACCOUNT_SID=your_twilio_account_sid
TWILIO_AUTH_TOKEN=your_twilio_auth_token
TWILIO_PHONE_NUMBER=your_twilio_phone_number
OPENAI_API_KEY=your_openai_api_key
```

3. **Run migrations:**
```bash
python manage.py makemigrations
python manage.py migrate
```

4. **Create superuser:**
```bash
python manage.py createsuperuser
```

5. **Start Redis (required for Celery):**
```bash
redis-server
```

6. **Start Celery worker (in a new terminal):**
```bash
source venv/bin/activate
celery -A calling_agent worker --loglevel=info
```

7. **Start Django server:**
```bash
python manage.py runserver
```

### Frontend Setup

1. **Install dependencies:**
```bash
cd frontend
npm install
```

2. **Start React development server:**
```bash
npm start
```

## API Endpoints

### Authentication
- `POST /api/auth/register/` - User registration
- `POST /api/auth/login/` - User login
- `GET /api/auth/profile/` - Get user profile

### Data Management
- `GET /api/data/leads/` - List leads
- `POST /api/data/leads/` - Create lead
- `GET /api/data/leads/stats/` - Lead statistics
- `POST /api/data/csv-uploads/` - Upload CSV
- `POST /api/data/csv-uploads/{id}/process/` - Process CSV

### Calls
- `GET /api/calls/calls/` - List calls
- `POST /api/calls/initiate_call/` - Initiate call
- `GET /api/calls/analytics/` - Call analytics

## Usage

1. **Register/Login**: Create an account or login with existing credentials
2. **Upload Data**: Upload CSV files with lead data (Name, Number, Product Interested)
3. **Manage Leads**: View, edit, and manage your leads
4. **Initiate Calls**: Click the phone icon to start automated calls
5. **View Analytics**: Monitor call performance and conversion rates

## CSV Format

Your CSV files should have the following columns:
- `Name`: Lead's name
- `Number`: Phone number
- `Product Interested`: Product or service they're interested in

## Configuration

### Twilio Setup
1. Create a Twilio account
2. Get your Account SID and Auth Token
3. Purchase a phone number
4. Update the environment variables

### OpenAI Setup
1. Get an OpenAI API key
2. Update the OPENAI_API_KEY in your .env file

## Development

### Running Tests
```bash
# Backend tests
python manage.py test

# Frontend tests
cd frontend
npm test
```

### Building for Production
```bash
# Frontend build
cd frontend
npm run build

# Django static files
python manage.py collectstatic
```

## Troubleshooting

1. **Redis Connection Error**: Make sure Redis is running on port 6379
2. **Twilio Errors**: Verify your Twilio credentials and phone number
3. **CORS Issues**: Check that the frontend URL is in CORS_ALLOWED_ORIGINS
4. **Database Issues**: Run migrations and check database connection

## License

This project is licensed under the MIT License.

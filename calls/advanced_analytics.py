"""
Advanced Analytics Services
Provides sentiment analysis, topic extraction, quality scoring, and predictive analytics
"""
from django.conf import settings
from .agent_helper import get_completion
import re


def analyze_sentiment(transcription):
    """
    Analyze sentiment of a conversation
    
    Args:
        transcription: The call transcription text
    
    Returns:
        tuple: (sentiment, confidence) where sentiment is 'positive', 'neutral', or 'negative'
               and confidence is a float between 0-1
    """
    if not transcription or not transcription.strip():
        return ('neutral', 0.0)
    
    try:
        prompt = f"""
        Analyze the sentiment of this phone call conversation. 
        Respond with ONLY one word: "positive", "neutral", or "negative", followed by a confidence score 0-1.
        
        Format your response as: SENTIMENT|CONFIDENCE
        Example: positive|0.85
        
        Conversation:
        {transcription[:2000]}  # Limit to first 2000 chars
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=20,
            temperature=0.1
        )
        
        # Parse result
        if '|' in result:
            sentiment, confidence_str = result.strip().split('|')
            sentiment = sentiment.strip().lower()
            try:
                confidence = float(confidence_str.strip())
                # Validate sentiment
                if sentiment not in ['positive', 'neutral', 'negative']:
                    sentiment = 'neutral'
                return (sentiment, min(1.0, max(0.0, confidence)))
            except ValueError:
                pass
        
        # Fallback: simple keyword-based sentiment
        return simple_sentiment_analysis(transcription)
        
    except Exception as e:
        print(f"Error in sentiment analysis: {e}")
        return simple_sentiment_analysis(transcription)


def simple_sentiment_analysis(text):
    """Simple keyword-based sentiment analysis fallback"""
    text_lower = text.lower()
    
    positive_keywords = ['interested', 'yes', 'sure', 'good', 'great', 'excellent', 'love', 'perfect', 'wonderful']
    negative_keywords = ['not interested', 'no', 'not', 'busy', 'wrong', 'bad', 'hate', 'terrible']
    
    positive_count = sum(1 for keyword in positive_keywords if keyword in text_lower)
    negative_count = sum(1 for keyword in negative_keywords if keyword in text_lower)
    
    if positive_count > negative_count:
        return ('positive', 0.6)
    elif negative_count > positive_count:
        return ('negative', 0.6)
    else:
        return ('neutral', 0.5)


def extract_topics(transcription):
    """
    Extract key topics and keywords from conversation
    
    Args:
        transcription: The call transcription text
    
    Returns:
        list: List of extracted topics/keywords
    """
    if not transcription or not transcription.strip():
        return []
    
    try:
        prompt = f"""
        Extract the key topics, concerns, and interests mentioned in this phone call conversation.
        Return a comma-separated list of topics. Focus on:
        - Product concerns (price, features, quality, compatibility)
        - Customer interests (budget, timeline, requirements)
        - Questions asked
        - Objections raised
        
        Respond with ONLY a comma-separated list, nothing else.
        Maximum 10 topics.
        
        Conversation:
        {transcription[:2000]}  # Limit to first 2000 chars
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=100,
            temperature=0.3
        )
        
        # Parse topics
        topics = [topic.strip() for topic in result.split(',') if topic.strip()]
        return topics[:10]  # Limit to 10 topics
        
    except Exception as e:
        print(f"Error in topic extraction: {e}")
        return []


def calculate_quality_score(call):
    """
    Calculate call quality score based on multiple factors
    
    Args:
        call: Call model instance
    
    Returns:
        int: Quality score 0-100
    """
    score = 0
    
    # Duration factor (0-30 points)
    if call.duration > 120:  # 2+ minutes
        score += 30
    elif call.duration > 60:  # 1-2 minutes
        score += 20
    elif call.duration > 30:  # 30s-1min
        score += 10
    
    # Sentiment factor (0-25 points)
    if call.sentiment_score == 'positive':
        score += 25
    elif call.sentiment_score == 'neutral':
        score += 15
    elif call.sentiment_score == 'negative':
        score += 5
    
    # Conversion factor (0-25 points)
    if call.conversion_status == 'converted':
        score += 25
    elif call.conversion_status in ['interested', 'callback_requested']:
        score += 15
    elif call.conversion_status == 'pending':
        score += 10
    
    # Engagement factor (0-20 points) - based on topics extracted
    if call.extracted_topics and len(call.extracted_topics) >= 5:
        score += 20
    elif call.extracted_topics and len(call.extracted_topics) >= 3:
        score += 12
    elif call.extracted_topics:
        score += 6
    
    return min(100, score)


def predict_conversion_probability(call):
    """
    Predict conversion probability based on call characteristics
    
    Args:
        call: Call model instance
    
    Returns:
        float: Conversion probability 0-1
    """
    probability = 0.0
    
    # Base probability from sentiment
    if call.sentiment_score == 'positive':
        probability += 0.3
    elif call.sentiment_score == 'neutral':
        probability += 0.15
    else:
        probability += 0.05
    
    # Duration impact
    if call.duration > 120:
        probability += 0.25
    elif call.duration > 60:
        probability += 0.15
    elif call.duration > 30:
        probability += 0.1
    
    # Topic engagement impact
    if call.extracted_topics:
        topic_count = len(call.extracted_topics)
        probability += min(0.2, topic_count * 0.03)
    
    # Quality score impact
    if call.quality_score > 70:
        probability += 0.15
    elif call.quality_score > 50:
        probability += 0.1
    
    # Current conversion status impact
    if call.conversion_status == 'converted':
        probability = 0.95  # Already converted
    elif call.conversion_status in ['interested', 'callback_requested']:
        probability += 0.1
    
    return min(1.0, max(0.0, probability))


def extract_competitor_mentions(transcription):
    """
    Extract competitor names mentioned in conversation
    
    Args:
        transcription: The call transcription text
    
    Returns:
        list: List of competitor names mentioned
    """
    if not transcription:
        return []
    
    # Common competitor patterns (can be expanded)
    competitor_patterns = [
        r'\b([A-Z][a-z]+)\s+(Properties|Realty|Homes|Estates)\b',
        r'\b(Competitor|Other company|Another agent|Different company)\b'
    ]
    
    competitors = []
    text = transcription
    
    # Look for patterns
    for pattern in competitor_patterns:
        matches = re.findall(pattern, text, re.IGNORECASE)
        if matches:
            competitors.extend([m[0] if isinstance(m, tuple) else m for m in matches])
    
    # Use AI to extract if pattern matching doesn't find much
    if len(competitors) == 0 and len(text) > 100:
        try:
            prompt = f"""
            Extract any competitor company names mentioned in this conversation.
            Return only company names, comma-separated. If none, return "none".
            
            Conversation: {text[:1000]}
            """
            
            result = get_completion(
                prompt=prompt,
                api_key=settings.OPENAI_API_KEY,
                model="gpt-3.5-turbo",
                max_tokens=50,
                temperature=0.1
            )
            
            if result.strip().lower() != 'none':
                competitors = [c.strip() for c in result.split(',') if c.strip()]
        except Exception as e:
            print(f"Error extracting competitors: {e}")
    
    return list(set(competitors))  # Remove duplicates


def detect_objections(transcription):
    """
    Detect types of objections raised in conversation
    
    Args:
        transcription: The call transcription text
    
    Returns:
        list: List of objection types (price, location, timing, etc.)
    """
    if not transcription:
        return []
    
    objection_keywords = {
        'price': ['too expensive', 'too high', 'cheaper', 'budget', 'afford', 'cost'],
        'features': ['missing', 'feature', 'capability', 'needs', 'want'],
        'timing': ['not ready', 'later', 'wait', 'timing', 'not now'],
        'quality': ['quality', 'reliability', 'durability', 'break', 'performance'],
        'compatibility': ['works with', 'compatible', 'integration', 'fit']
    }
    
    objections = []
    text_lower = transcription.lower()
    
    for objection_type, keywords in objection_keywords.items():
        if any(keyword in text_lower for keyword in keywords):
            objections.append(objection_type)
    
    return objections

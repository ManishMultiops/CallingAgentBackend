"""
Call Termination Detection Agent using OpenAI Agents SDK
"""
import re
from django.conf import settings
from .agent_helper import get_completion


def detect_call_termination(user_input):
    """Detect if user wants to end the call using AI"""
    try:
        if not user_input or not user_input.strip():
            return False
            
        if not settings.OPENAI_API_KEY:
            # Fallback to keyword detection if no API key
            return detect_call_termination_fallback(user_input)
        
        # Use AI to detect termination intent with Agents SDK
        prompt = f"""
        Analyze the following user input to determine if they want to end the call or are not interested in continuing the conversation.
        
        User input: "{user_input}"
        
        Respond with only "YES" if the user wants to end the call or is not interested, or "NO" if they want to continue the conversation.
        
        Examples of termination/not interested:
        - "No thanks"
        - "No thanks you so much"
        - "I'm not interested"
        - "Goodbye"
        - "I have to go"
        - "Not right now"
        - "I'm busy"
        - "No thank you"
        - "I don't want this"
        - "Stop calling"
        - "I already have what I need"
        - "Not for me"
        - "Okay, thank you"
        - "Okay thanks"
        - "Thank you"
        - "Thanks"
        - "Okay"
        - "Alright, thank you"
        - "That's all, thank you"
        - "I'm good, thank you"
        - "No more questions, thank you"
        
        Examples of NOT termination (want to continue):
        - "Tell me more"
        - "What's the price?"
        - "I'm interested"
        - "Can you send me details?"
        - "When can I see it?"
        - "What are the features?"
        - "How much does it cost?"
        """
        
        result = get_completion(
            prompt=prompt,
            api_key=settings.OPENAI_API_KEY,
            model="gpt-3.5-turbo",
            max_tokens=10,
            temperature=0.1
        ).strip().upper()
        return result == "YES"
        
    except Exception as e:
        print(f"Error in AI termination detection: {e}")
        return detect_call_termination_fallback(user_input)


def detect_call_termination_fallback(user_input):
    """Fallback termination detection using keyword lists"""
    # First, validate that input contains actual English words (not just random characters)
    # This prevents false positives from noise/random text
    import re as re_module
    words = user_input.split()
    english_chars = sum(1 for word in words for char in word if char.isalpha() and ord(char) < 128)
    total_chars = sum(len(word) for word in words if word)
    
    # If less than 50% of characters are English letters, likely noise - don't terminate
    if total_chars > 0 and english_chars / total_chars < 0.5:
        print(f"Termination rejected: Input contains too many non-English characters: '{user_input}'")
        return False
    
    # Check if input is too short or contains mostly special characters (likely noise)
    alphanumeric_ratio = sum(1 for c in user_input if c.isalnum()) / len(user_input) if user_input else 0
    if alphanumeric_ratio < 0.4:
        print(f"Termination rejected: Input contains too many special characters: '{user_input}'")
        return False
    
    termination_keywords = [
        # English termination phrases
        'no thanks', 'no thank you', 'not interested', 'not interested',
        'goodbye', 'bye', 'bye bye', 'see you', 'talk to you later',
        'hang up', 'end call', 'stop calling', 'don\'t call',
        'not now', 'busy', 'not available', 'can\'t talk',
        'have to go', 'got to go', 'need to go', 'gotta go',
        'no thank you', 'no thanks', 'not right now', 'later',
        'not today', 'maybe later', 'not interested right now',
        'don\'t want', 'don\'t need', 'not looking for',
        'already have', 'already bought', 'already decided',
        'not interested', 'no', 'no way', 'definitely not',
        'i\'m not interested', 'i don\'t want', 'i don\'t need',
        'i\'m busy', 'i can\'t', 'i can not', 'not for me',
        'not looking', 'no interest', 'no thank', 'thanks but no',
        # Polite endings
        # Polite endings - REMOVED to prevent premature termination
        # 'okay thank you', 'okay thanks', 'ok thanks', 'ok thank you',
        # 'thank you', 'thanks', 'thank you so much', 'thanks a lot',
        # 'alright thank you', 'alright thanks', 'that\'s all thank you',
        # 'that\'s all thanks', 'i\'m good thank you', 'i\'m good thanks',
        'no more questions thank you', 'no more questions thanks',
        'that\'s it thank you', 'that\'s it thanks', 'all set thank you',
        'all set thanks', 'i\'m done thank you', 'i\'m done thanks',
        
        # Hindi termination phrases
        'नहीं धन्यवाद', 'धन्यवाद नहीं', 'रुचि नहीं', 'दिलचस्पी नहीं',
        'अलविदा', 'बाय', 'बाय बाय', 'फिर मिलते हैं', 'बाद में बात करते हैं',
        'फोन काटना', 'कॉल बंद करना', 'कॉल नहीं करना', 'कॉल मत करना',
        'अभी नहीं', 'व्यस्त', 'उपलब्ध नहीं', 'बात नहीं कर सकते',
        'जाना है', 'जाना होगा', 'जाना पड़ेगा', 'जाना है',
        'धन्यवाद नहीं', 'नहीं धन्यवाद', 'अभी नहीं', 'बाद में',
        'आज नहीं', 'शायद बाद में', 'अभी रुचि नहीं',
        'नहीं चाहिए', 'नहीं चाहिए', 'खोज नहीं कर रहे',
        'पहले से है', 'पहले से खरीदा', 'पहले से तय',
        'रुचि नहीं', 'नहीं', 'बिल्कुल नहीं', 'कतई नहीं',
        'मुझे रुचि नहीं', 'मुझे नहीं चाहिए', 'मुझे नहीं चाहिए',
        'मैं व्यस्त हूं', 'मैं नहीं कर सकता', 'मैं नहीं कर सकता', 'मेरे लिए नहीं',
        'खोज नहीं कर रहे', 'रुचि नहीं', 'धन्यवाद नहीं', 'धन्यवाद लेकिन नहीं',
        
        # Chinese termination phrases
        '不谢谢', '谢谢不', '不感兴趣', '没兴趣',
        '再见', '拜拜', '拜拜拜拜', '回头见', '以后再聊',
        '挂电话', '结束通话', '不要打电话', '别打电话',
        '现在不行', '忙', '没空', '不能说话',
        '要走了', '得走了', '需要走了', '必须走了',
        '谢谢不', '不谢谢', '现在不行', '以后',
        '今天不行', '也许以后', '现在不感兴趣',
        '不想要', '不需要', '不寻找',
        '已经有了', '已经买了', '已经决定了',
        '不感兴趣', '不', '绝对不', '肯定不',
        '我不感兴趣', '我不想要', '我不需要',
        '我很忙', '我不能', '我不能', '不适合我',
        '不寻找', '没兴趣', '谢谢不', '谢谢但不要',
        
        # French termination phrases
        'non merci', 'pas intéressé', 'pas intéressée', 'plus tard', 'au revoir',
        'raccrocher', 'arrêter d\'appeler', 'ne pas appeler', 'pas maintenant',
        'occupé', 'occupée', 'pas disponible', 'peut pas parler',
        'dois y aller', 'je dois partir', 'pas aujourd\'hui', 'peut-être plus tard',
        'pas envie', 'pas besoin', 'déjà choisi', 'déjà acheté',
        'pas pour moi', 'pas de questions', 'c\'est tout merci'
    ]
    
    user_input_lower = user_input.lower().strip()
    
    # Require minimum length for termination detection (avoid single characters or very short noise)
    if len(user_input_lower) < 2:
        print(f"Termination rejected: Input too short: '{user_input}'")
        return False
    
    # Check for direct termination phrases (exact or contained match)
    for keyword in termination_keywords:
        # Use word boundary matching for better accuracy (avoid partial matches in random text)
        if len(keyword) >= 3:  # For longer keywords, check if it's a word
            # Check if keyword appears as a complete word or phrase
            if keyword in user_input_lower:
                # Additional validation: ensure it's not just a substring in random text
                # Check if surrounding context makes sense
                keyword_index = user_input_lower.find(keyword)
                if keyword_index >= 0:
                    # Check if it's at word boundaries or start/end of string
                    before_char = user_input_lower[keyword_index - 1] if keyword_index > 0 else ' '
                    after_char = user_input_lower[keyword_index + len(keyword)] if keyword_index + len(keyword) < len(user_input_lower) else ' '
                    
                    # If surrounded by spaces or at boundaries, it's likely a real phrase
                    if (before_char in ' ,.!?;:' or keyword_index == 0) and (after_char in ' ,.!?;:' or keyword_index + len(keyword) == len(user_input_lower)):
                        print(f"Termination detected: '{keyword}' in '{user_input_lower}'")
                        return True
        else:
            # For short keywords, check exact match or as complete word
            if keyword == user_input_lower or f' {keyword} ' in f' {user_input_lower} ' or user_input_lower.startswith(keyword + ' ') or user_input_lower.endswith(' ' + keyword):
                print(f"Termination detected: '{keyword}' in '{user_input_lower}'")
                return True
    
    # Check for patterns like "no, thanks" or "okay, thank you"
    termination_patterns = [
        r'^no\s*,?\s*thanks?$',
        r'^no\s*,?\s*thank\s+you$',
        r'^not\s+interested$',
        r'^not\s+right\s+now$',
        r'^not\s+today$',
        r'^no$',
        r'^no\s*way$',
        r'^definitely\s+not$',
        r'^i\'\s*m\s+not\s+interested$',
        r'^i\s+don\'\s*t\s+want$',
        r'^i\s+don\'\s*t\s+need$',
        r'^i\'\s*m\s+busy$',
        r'^i\s+can\'\s*t$',
        # Polite endings - only when "okay" is combined with thanks
        r'^ok(ay)?\s*,?\s*(thank\s+you|thanks?)$',
        r'^alright\s*,?\s*(thank\s+you|thanks?)$',
        r'^that\'\s*s\s+all\s*,?\s*(thank\s+you|thanks?)$',
        r'^i\'\s*m\s+good\s*,?\s*(thank\s+you|thanks?)$',
        r'^no\s+more\s+questions\s*,?\s*(thank\s+you|thanks?)$',
        r'^that\'\s*s\s+it\s*,?\s*(thank\s+you|thanks?)$',
        r'^all\s+set\s*,?\s*(thank\s+you|thanks?)$',
        r'^i\'\s*m\s+done\s*,?\s*(thank\s+you|thanks?)$',
        # Mixed polite refusal patterns
        r'^no\s*,?\s*thanks?\s*(you)?\s*(so\s+much|very\s+much|a\s+lot)?$',
        r'^no\s*,?\s*thank\s+you\s*(so\s+much|very\s+much|a\s+lot)?$',
        # Standalone thank you - REMOVED to avoid false positives
        # r'^(thank\s+you|thanks?)(\s+(so\s+much|a\s+lot|very\s+much|anyway|for\s+your\s+help))?$'
    ]
    
    for pattern in termination_patterns:
        if re.match(pattern, user_input_lower):
            print(f"Termination pattern matched: '{pattern}' in '{user_input_lower}'")
            return True
    
    return False


def generate_termination_response(user_input, property_context=None, language='en'):
    """Generate a polite termination response"""
    try:
        # Determine the tone of the termination
        user_input_lower = user_input.lower()
        
        # Hindi termination phrases
        hindi_not_interested = ['रुचि नहीं', 'दिलचस्पी नहीं', 'नहीं चाहिए', 'नहीं चाहिए', 'पहले से है']
        hindi_busy = ['व्यस्त', 'उपलब्ध नहीं', 'बात नहीं कर सकते', 'अभी नहीं']
        hindi_goodbye = ['अलविदा', 'बाय', 'जाना है', 'जाना होगा']
        
        # Chinese termination phrases
        chinese_not_interested = ['不感兴趣', '没兴趣', '不想要', '不需要', '已经有了']
        chinese_busy = ['忙', '没空', '不能说话', '现在不行']
        chinese_goodbye = ['再见', '拜拜', '要走了', '得走了']
        
        # English termination phrases
        english_not_interested = ['not interested', 'don\'t want', 'don\'t need', 'already have']
        english_busy = ['busy', 'can\'t talk', 'not available', 'not now']
        english_goodbye = ['goodbye', 'bye', 'have to go', 'got to go']
        
        if language == 'hi':
            # Hindi responses
            if any(word in user_input_lower for word in hindi_not_interested):
                response = "मैं पूरी तरह समझता हूं। आज मुझसे बात करने के लिए समय निकालने के लिए धन्यवाद। "
                response += "अगर आपका मन बदल जाए या आप किसी ऐसे व्यक्ति को जानते हैं जो हमारी संपत्तियों में रुचि रखता हो, "
                response += "तो कृपया संपर्क करने में संकोच न करें। आपका दिन शुभ हो!"
                
            elif any(word in user_input_lower for word in hindi_busy):
                response = "कोई बात नहीं! मैं समझता हूं कि आप व्यस्त हैं। "
                response += "मुझसे बात करने के लिए समय निकालने के लिए धन्यवाद। "
                response += "अगर आप किसी सुविधाजनक समय पर हमारी संपत्तियों के बारे में चर्चा करना चाहते हैं, "
                response += "तो कृपया हमसे संपर्क करने में संकोच न करें। आपका दिन शुभ हो!"
                
            elif any(word in user_input_lower for word in hindi_goodbye):
                response = "बिल्कुल! आज आपका समय देने के लिए बहुत धन्यवाद। "
                response += "आपसे बात करना खुशी की बात थी। "
                response += "आपका दिन शुभ हो और अपना ख्याल रखें!"
                
            else:
                response = "मैं समझता हूं। आज मुझसे बात करने के लिए समय निकालने के लिए धन्यवाद। "
                response += "अगर भविष्य में हमारी संपत्तियों के बारे में कोई सवाल हो, "
                response += "तो कृपया हमसे संपर्क करने में संकोच न करें। आपका दिन शुभ हो!"
        elif language == 'zh':
            # Chinese responses
            if any(word in user_input_lower for word in chinese_not_interested):
                response = "我完全理解。感谢您今天抽出时间与我交谈。 "
                response += "如果您改变主意或认识任何可能对我们房产感兴趣的人， "
                response += "请不要犹豫与我们联系。祝您有美好的一天！"
                
            elif any(word in user_input_lower for word in chinese_busy):
                response = "没问题！我理解您很忙。 "
                response += "感谢您抽出时间与我交谈。 "
                response += "如果您想在更方便的时间讨论我们的房产， "
                response += "请随时联系我们。祝您有美好的一天！"
                
            elif any(word in user_input_lower for word in chinese_goodbye):
                response = "当然！非常感谢您今天的时间。 "
                response += "与您交谈很愉快。 "
                response += "祝您有美好的一天，保重！"
                
            else:
                response = "我理解。感谢您今天抽出时间与我交谈。 "
                response += "如果您将来对我们的房产有任何问题， "
                response += "请不要犹豫与我们联系。祝您有美好的一天！"
        elif language == 'fr':
            # French responses
            if any(word in user_input_lower for word in ['pas intéressé', 'pas intéressée', 'pas besoin', 'pas envie']):
                response = "Je comprends parfaitement. Merci d'avoir pris le temps de me parler aujourd'hui. "
                response += "Si vous changez d'avis ou connaissez quelqu'un qui pourrait être intéressé par nos propriétés, "
                response += "n'hésitez pas à nous contacter. Passez une excellente journée !"
                
            elif any(word in user_input_lower for word in ['occupé', 'occupée', 'pas maintenant', 'plus tard']):
                response = "Pas de problème ! Je comprends que vous soyez occupé. "
                response += "Merci d'avoir pris un moment pour me parler. "
                response += "Si vous souhaitez discuter de nos propriétés à un moment plus opportun, "
                response += "n'hésitez pas à nous recontacter. Bonne journée !"
                
            elif any(word in user_input_lower for word in ['au revoir', 'dois y aller', 'dois partir']):
                response = "Bien sûr ! Merci beaucoup pour votre temps aujourd'hui. "
                response += "Ce fut un plaisir de discuter avec vous. "
                response += "Passez une excellente journée et prenez soin de vous !"
                
            else:
                response = "Je comprends. Merci d'avoir pris le temps de me parler aujourd'hui. "
                response += "Si vous avez des questions sur nos propriétés à l'avenir, "
                response += "n'hésitez pas à nous contacter. Passez une excellente journée !"
        else:
            # English responses (original)
            if any(word in user_input_lower for word in english_not_interested):
                response = "I completely understand. Thank you for taking the time to speak with me today. "
                response += "If you change your mind or know anyone who might be interested in our properties, "
                response += "please don't hesitate to reach out. Have a wonderful day!"
                
            elif any(word in user_input_lower for word in english_busy):
                response = "No problem at all! I understand you're busy. "
                response += "Thank you for taking a moment to speak with me. "
                response += "If you'd like to discuss our properties at a more convenient time, "
                response += "please feel free to contact us. Have a great day!"
                
            elif any(word in user_input_lower for word in english_goodbye):
                response = "Of course! Thank you so much for your time today. "
                response += "It was a pleasure speaking with you. "
                response += "Have a wonderful day and take care!"
                
            else:
                response = "I understand. Thank you for taking the time to speak with me today. "
                response += "If you have any questions about our properties in the future, "
                response += "please don't hesitate to contact us. Have a great day!"
        
        return {
            'response': response,
            'should_terminate': True,
            'termination_type': 'polite'
        }
        
    except Exception as e:
        print(f"Error in generate_termination_response: {e}")
        return {
            'response': "Thank you for your time today. Have a great day!",
            'should_terminate': True,
            'termination_type': 'generic'
        }


def should_interrupt_bot_speech(user_input):
    """Detect if user is trying to interrupt bot speech"""
    if not user_input or not user_input.strip():
        return False
        
    interrupt_keywords = [
        'wait', 'hold on', 'stop', 'pause', 'excuse me',
        'sorry', 'interrupt', 'can i say', 'let me say',
        'quick question', 'one more thing', 'actually',
        'wait wait', 'hold on hold on', 'stop stop',
        'excuse me sorry', 'can i interrupt', 'let me ask',
        'quick question', 'one second', 'real quick',
        'before you continue', 'can i ask', 'let me tell you'
    ]
    
    user_input_lower = user_input.lower().strip()
    
    # Check for interruption phrases
    for keyword in interrupt_keywords:
        if keyword in user_input_lower:
            print(f"Interruption detected: '{keyword}' in '{user_input_lower}'")
            return True
    
    # Check for patterns that suggest interruption
    interrupt_patterns = [
        r'^(wait|hold on|stop|pause)',
        r'^(excuse me|sorry)',
        r'^(can i|let me|actually)',
        r'^(quick|one more|real quick)',
        r'^(before you|can i ask|let me tell)'
    ]
    
    for pattern in interrupt_patterns:
        if re.match(pattern, user_input_lower):
            print(f"Interruption pattern matched: '{pattern}' in '{user_input_lower}'")
            return True
    
    return False


def generate_interruption_response(user_input):
    """Generate response when user interrupts bot speech"""
    try:
        user_input_lower = user_input.lower().strip()
        
        if any(word in user_input_lower for word in ['wait', 'hold on', 'stop', 'pause']):
            response = "Of course, I'm listening. What would you like to say?"
        elif any(word in user_input_lower for word in ['sorry', 'excuse me']):
            response = "No need to apologize! Please go ahead, I'm listening."
        elif any(word in user_input_lower for word in ['quick question', 'one more thing']):
            response = "Absolutely, go ahead with your question."
        else:
            response = "I'm listening. Please go ahead."
        
        return {
            'response': response,
            'should_pause_bot': True,
            'interruption_handled': True
        }
        
    except Exception as e:
        print(f"Error in generate_interruption_response: {e}")
        return {
            'response': "I'm listening. Please go ahead.",
            'should_pause_bot': True,
            'interruption_handled': True
        }

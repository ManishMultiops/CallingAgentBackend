"""
Property Recommendation Engine
Intelligently recommends properties for leads based on preferences
"""
from data_management.models import Property, Lead
from django.db.models import Q
from decimal import Decimal


def extract_price_range(budget_text):
    """
    Extract min and max price from budget text
    
    Args:
        budget_text: Text like "₹50L - ₹1Cr" or "50 lakhs to 1 crore"
    
    Returns:
        tuple: (min_price, max_price) in Decimal or None
    """
    if not budget_text:
        return (None, None)
    
    import re
    
    # Convert text to numbers
    # Handle formats: ₹50L, 50L, ₹50,00,000, 50 lakhs, 1Cr, 1 crore
    text_lower = budget_text.lower()
    
    # Extract numbers
    numbers = re.findall(r'[\d,]+', text_lower.replace(',', ''))
    
    # Convert to actual values
    def parse_amount(num_str):
        try:
            num = float(num_str.replace(',', ''))
            
            # Check for lakhs (L) or crores (Cr)
            if 'l' in text_lower or 'lakh' in text_lower:
                return Decimal(num * 100000)
            elif 'cr' in text_lower or 'crore' in text_lower:
                return Decimal(num * 10000000)
            else:
                # Assume it's already in rupees
                return Decimal(num)
        except:
            return None
    
    amounts = [parse_amount(n) for n in numbers if parse_amount(n)]
    
    if len(amounts) >= 2:
        return (min(amounts), max(amounts))
    elif len(amounts) == 1:
        # Single amount - use as max, assume min is 0
        return (Decimal(0), amounts[0])
    
    return (None, None)


def recommend_properties(lead, limit=5):
    """
    Recommend properties for a lead based on preferences
    
    Args:
        lead: Lead model instance
        limit: Maximum number of recommendations
    
    Returns:
        list: List of Property instances ranked by relevance
    """
    user = lead.user
    queryset = Property.objects.filter(user=user, is_active=True)
    
    # Start with base score for each property
    property_scores = {}
    
    # Score 1: Property match (if lead already has a property)
    if lead.property:
        property_scores[lead.property.id] = 100  # Perfect match
    
    # Score 2: Budget match (0-30 points)
    if lead.preferred_budget_range:
        min_price, max_price = extract_price_range(lead.preferred_budget_range)
        
        if min_price and max_price:
            for prop in queryset.exclude(id=lead.property.id if lead.property else None):
                prop_price = Decimal(str(prop.price))
                score = 0
                
                if min_price <= prop_price <= max_price:
                    score = 30  # Perfect match
                elif prop_price <= max_price * 1.2:  # Within 20% of max
                    score = 20  # Close match
                elif prop_price <= max_price * 1.5:  # Within 50% of max
                    score = 10  # Partial match
                
                if prop.id not in property_scores:
                    property_scores[prop.id] = 0
                property_scores[prop.id] += score
    
    # Score 3: Location match (0-25 points)
    if lead.preferred_locations:
        for prop in queryset.exclude(id=lead.property.id if lead.property else None):
            score = 0
            prop_location_lower = prop.location.lower()
            
            for preferred_loc in lead.preferred_locations:
                if preferred_loc.lower() in prop_location_lower or prop_location_lower in preferred_loc.lower():
                    score = 25  # Location match
                    break
            
            if prop.id not in property_scores:
                property_scores[prop.id] = 0
            property_scores[prop.id] += score
    
    # Score 4: Property requirements match (0-20 points)
    if lead.extracted_preferences and 'requirements' in lead.extracted_preferences:
        requirements = lead.extracted_preferences['requirements']
        
        for prop in queryset.exclude(id=lead.property.id if lead.property else None):
            score = 0
            prop_text = f"{prop.name} {prop.description or ''} {prop.amenities or ''}".lower()
            
            # Check if property matches any requirements
            for req in requirements:
                if req.lower() in prop_text:
                    score += 5  # 5 points per matching requirement
            
            score = min(20, score)  # Cap at 20 points
            
            if prop.id not in property_scores:
                property_scores[prop.id] = 0
            property_scores[prop.id] += score
    
    # Score 5: Property type from product_interested (0-15 points)
    if lead.product_interested:
        product_lower = lead.product_interested.lower()
        type_mapping = {
            'apartment': 'apartment',
            'flat': 'apartment',
            'villa': 'villa',
            'house': 'villa',
            'plot': 'plot',
            'land': 'plot',
            'commercial': 'commercial',
            'office': 'office',
            'shop': 'shop',
            'retail': 'shop'
        }
        
        for keyword, prop_type in type_mapping.items():
            if keyword in product_lower:
                for prop in queryset.exclude(id=lead.property.id if lead.property else None):
                    if prop.property_type == prop_type:
                        if prop.id not in property_scores:
                            property_scores[prop.id] = 0
                        property_scores[prop.id] += 15
                break
    
    # Score 6: Amenity match from preferences (0-10 points)
    if lead.extracted_preferences and 'requirements' in lead.extracted_preferences:
        requirements = [r.lower() for r in lead.extracted_preferences['requirements']]
        amenity_keywords = ['gym', 'pool', 'parking', 'garden', 'security', 'elevator', 'park', 'playground']
        
        for prop in queryset.exclude(id=lead.property.id if lead.property else None):
            if prop.amenities:
                prop_amenities = prop.amenities.lower()
                score = 0
                
                for keyword in amenity_keywords:
                    if keyword in requirements and keyword in prop_amenities:
                        score += 2  # 2 points per matching amenity
                
                score = min(10, score)
                
                if prop.id not in property_scores:
                    property_scores[prop.id] = 0
                property_scores[prop.id] += score
    
    # Get all scored properties
    property_ids = list(property_scores.keys())
    
    if not property_ids:
        # No matches found - return all properties ordered by creation date
        return list(queryset[:limit])
    
    # Sort by score (descending)
    sorted_ids = sorted(property_ids, key=lambda x: property_scores[x], reverse=True)
    
    # Get properties in score order
    properties_dict = {p.id: p for p in queryset.filter(id__in=sorted_ids)}
    recommended = [properties_dict[pid] for pid in sorted_ids if pid in properties_dict]
    
    return recommended[:limit]


def get_recommendation_score(property, lead):
    """
    Get recommendation score for a specific property-lead pair
    
    Args:
        property: Property instance
        lead: Lead instance
    
    Returns:
        int: Recommendation score 0-100
    """
    score = 0
    
    # Budget match
    if lead.preferred_budget_range:
        min_price, max_price = extract_price_range(lead.preferred_budget_range)
        if min_price and max_price:
            prop_price = Decimal(str(property.price))
            if min_price <= prop_price <= max_price:
                score += 30
            elif prop_price <= max_price * 1.2:
                score += 20
            elif prop_price <= max_price * 1.5:
                score += 10
    
    # Location match
    if lead.preferred_locations:
        prop_location_lower = property.location.lower()
        for loc in lead.preferred_locations:
            if loc.lower() in prop_location_lower:
                score += 25
                break
    
    # Requirements match
    if lead.extracted_preferences and 'requirements' in lead.extracted_preferences:
        requirements = lead.extracted_preferences['requirements']
        prop_text = f"{property.name} {property.description or ''} {property.amenities or ''}".lower()
        matches = sum(1 for req in requirements if req.lower() in prop_text)
        score += min(20, matches * 5)
    
    # Type match
    if lead.product_interested:
        product_lower = lead.product_interested.lower()
        if property.property_type in product_lower or product_lower in property.property_type:
            score += 15
    
    # Amenity match
    if property.amenities and lead.extracted_preferences:
        prop_amenities = property.amenities.lower()
        amenity_keywords = ['gym', 'pool', 'parking', 'garden', 'security', 'elevator']
        if 'requirements' in lead.extracted_preferences:
            requirements = [r.lower() for r in lead.extracted_preferences['requirements']]
            matches = sum(1 for kw in amenity_keywords if kw in requirements and kw in prop_amenities)
            score += min(10, matches * 2)
    
    return min(100, score)

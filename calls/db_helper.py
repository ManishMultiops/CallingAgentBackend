"""
Database Helper Functions for Agent
Provides functions to query property database for accurate information
"""
from data_management.models import Property


def search_properties_by_type(user, property_type=None):
    """
    Search for properties by type
    
    Args:
        user: User instance to filter properties by
        property_type: Optional property type filter (apartment, villa, plot, commercial, office, shop)
    
    Returns:
        List of property dictionaries with relevant information
    """
    queryset = Property.objects.filter(user=user, is_active=True)
    
    if property_type:
        queryset = queryset.filter(property_type=property_type.lower())
    
    properties = []
    for prop in queryset[:10]:  # Limit to 10 results
        try:
            price = int(float(prop.price))
            price_formatted = f"₹{price:,}"
        except (ValueError, TypeError):
            price_formatted = f"₹{prop.price}"
        
        properties.append({
            'id': prop.id,
            'name': prop.name,
            'property_type': prop.property_type,
            'location': prop.location,
            'price': price_formatted,
            'price_raw': float(prop.price),
            'area': prop.area,
            'description': prop.description or '',
            'amenities': prop.amenities or '',
        })
    
    return properties


def search_properties_by_location(user, location_keyword=None):
    """
    Search for properties by location keyword
    
    Args:
        user: User instance to filter properties by
        location_keyword: Keyword to search in location field
    
    Returns:
        List of property dictionaries
    """
    queryset = Property.objects.filter(user=user, is_active=True)
    
    if location_keyword:
        queryset = queryset.filter(location__icontains=location_keyword)
    
    properties = []
    for prop in queryset[:10]:  # Limit to 10 results
        try:
            price = int(float(prop.price))
            price_formatted = f"₹{price:,}"
        except (ValueError, TypeError):
            price_formatted = f"₹{prop.price}"
        
        properties.append({
            'id': prop.id,
            'name': prop.name,
            'property_type': prop.property_type,
            'location': prop.location,
            'price': price_formatted,
            'price_raw': float(prop.price),
            'area': prop.area,
            'description': prop.description or '',
            'amenities': prop.amenities or '',
        })
    
    return properties


def search_properties_by_price_range(user, min_price=None, max_price=None):
    """
    Search for properties within a price range
    
    Args:
        user: User instance to filter properties by
        min_price: Minimum price (optional)
        max_price: Maximum price (optional)
    
    Returns:
        List of property dictionaries
    """
    queryset = Property.objects.filter(user=user, is_active=True)
    
    if min_price:
        queryset = queryset.filter(price__gte=min_price)
    
    if max_price:
        queryset = queryset.filter(price__lte=max_price)
    
    properties = []
    for prop in queryset[:10]:  # Limit to 10 results
        try:
            price = int(float(prop.price))
            price_formatted = f"₹{price:,}"
        except (ValueError, TypeError):
            price_formatted = f"₹{prop.price}"
        
        properties.append({
            'id': prop.id,
            'name': prop.name,
            'property_type': prop.property_type,
            'location': prop.location,
            'price': price_formatted,
            'price_raw': float(prop.price),
            'area': prop.area,
            'description': prop.description or '',
            'amenities': prop.amenities or '',
        })
    
    return properties


def search_properties_by_amenities(user, amenity_keywords=None):
    """
    Search for properties by amenities
    
    Args:
        user: User instance to filter properties by
        amenity_keywords: List of keywords to search in amenities field
    
    Returns:
        List of property dictionaries
    """
    queryset = Property.objects.filter(user=user, is_active=True)
    
    if amenity_keywords:
        # Search for any of the keywords in amenities
        from django.db.models import Q
        query = Q()
        for keyword in amenity_keywords:
            query |= Q(amenities__icontains=keyword)
        queryset = queryset.filter(query)
    
    properties = []
    for prop in queryset[:10]:  # Limit to 10 results
        try:
            price = int(float(prop.price))
            price_formatted = f"₹{price:,}"
        except (ValueError, TypeError):
            price_formatted = f"₹{prop.price}"
        
        properties.append({
            'id': prop.id,
            'name': prop.name,
            'property_type': prop.property_type,
            'location': prop.location,
            'price': price_formatted,
            'price_raw': float(prop.price),
            'area': prop.area,
            'description': prop.description or '',
            'amenities': prop.amenities or '',
        })
    
    return properties


def get_property_details(user, property_id=None, property_name=None):
    """
    Get detailed information about a specific property
    
    Args:
        user: User instance to filter properties by
        property_id: Property ID (optional)
        property_name: Property name to search (optional)
    
    Returns:
        Property dictionary or None if not found
    """
    queryset = Property.objects.filter(user=user, is_active=True)
    
    if property_id:
        queryset = queryset.filter(id=property_id)
    elif property_name:
        queryset = queryset.filter(name__icontains=property_name)
    else:
        return None
    
    prop = queryset.first()
    
    if not prop:
        return None
    
    try:
        price = int(float(prop.price))
        price_formatted = f"₹{price:,}"
    except (ValueError, TypeError):
        price_formatted = f"₹{prop.price}"
    
    return {
        'id': prop.id,
        'name': prop.name,
        'property_type': prop.property_type,
        'location': prop.location,
        'price': price_formatted,
        'price_raw': float(prop.price),
        'area': prop.area,
        'description': prop.description or '',
        'amenities': prop.amenities or '',
    }


def get_all_property_types(user):
    """
    Get list of available property types for this user
    
    Args:
        user: User instance
    
    Returns:
        List of unique property types
    """
    types = Property.objects.filter(user=user, is_active=True).values_list('property_type', flat=True).distinct()
    return list(types)


def format_property_summary(property_dict):
    """
    Format a property dictionary into a readable summary string
    
    Args:
        property_dict: Property dictionary from search functions
    
    Returns:
        Formatted string summary
    """
    if not property_dict:
        return "No property found."
    
    summary = f"{property_dict['name']}"
    summary += f" - {property_dict['property_type'].title()}"
    summary += f" in {property_dict['location']}"
    summary += f" | Price: {property_dict['price']}"
    if property_dict['area']:
        summary += f" | Area: {property_dict['area']}"
    if property_dict['amenities']:
        amenities_list = property_dict['amenities'].split(',')[:3]  # First 3 amenities
        summary += f" | Amenities: {', '.join([a.strip() for a in amenities_list])}"
    
    return summary


def get_all_amenities_from_database(user):
    """
    Get all unique amenities from all properties in the database dynamically
    
    Args:
        user: User instance
    
    Returns:
        Set of unique amenity keywords extracted from all properties
    """
    properties = Property.objects.filter(user=user, is_active=True)
    all_amenities = set()
    
    for prop in properties:
        if prop.amenities:
            # Split amenities by comma and clean them
            amenities_list = [a.strip().lower() for a in prop.amenities.split(',') if a.strip()]
            all_amenities.update(amenities_list)
    
    return all_amenities

"""
Database Helper Functions for Agent
Provides functions to query product database for accurate information
"""
from data_management.models import Product


def search_products(user, query=None):
    """
    Search for products by query
    
    Args:
        user: User instance to filter products by
        query: Optional query filter
    
    Returns:
        List of product dictionaries
    """
    queryset = Product.objects.filter(user=user, is_active=True)
    
    if query:
        from django.db.models import Q
        queryset = queryset.filter(
            Q(title__icontains=query) |
            Q(description__icontains=query)
        )
    
    products = []
    for prod in queryset[:10]:  # Limit to 10 results
        products.append({
            'id': prod.id,
            'title': prod.title,
            'description': prod.description or '',
        })
    
    return products


def get_product_details(user, product_id=None, product_title=None):
    """
    Get detailed information about a specific product
    
    Args:
        user: User instance to filter products by
        product_id: Product ID (optional)
        product_title: Product title to search (optional)
    
    Returns:
        Product dictionary or None if not found
    """
    queryset = Product.objects.filter(user=user, is_active=True)
    
    if product_id:
        queryset = queryset.filter(id=product_id)
    elif product_title:
        queryset = queryset.filter(title__icontains=product_title)
    else:
        return None
    
    prod = queryset.first()
    
    if not prod:
        return None
    
    return {
        'id': prod.id,
        'title': prod.title,
        'description': prod.description or '',
    }


def format_product_summary(product_dict):
    """
    Format a product dictionary into a readable summary string
    
    Args:
        product_dict: Product dictionary from search functions
    
    Returns:
        Formatted string summary
    """
    if not product_dict:
        return "No product found."
    
    summary = f"{product_dict['title']}"
    if product_dict.get('description'):
        # First 100 chars of description
        desc = product_dict['description']
        summary += f" - {desc[:100]}..." if len(desc) > 100 else f" - {desc}"
    
    return summary

"""
Product Recommendation Engine
Intelligently recommends products for leads based on preferences
"""
from data_management.models import Product, Lead
from django.db.models import Q


def recommend_products(lead, limit=5):
    """
    Recommend products for a lead based on preferences
    
    Args:
        lead: Lead model instance
        limit: Maximum number of recommendations
    
    Returns:
        list: List of Product instances ranked by relevance
    """
    user = lead.user
    queryset = Product.objects.filter(user=user, is_active=True)
    
    # Start with base score for each product
    product_scores = {}
    
    # Score 1: Product match (if lead already has a product)
    if lead.product:
        product_scores[lead.product.id] = 100  # Perfect match
    
    # Score 2: Text matching based on product interest and preferences
    search_keywords = []
    if lead.product_interested:
        search_keywords.append(lead.product_interested.lower())
    
    if lead.extracted_preferences and 'requirements' in lead.extracted_preferences:
        search_keywords.extend([r.lower() for r in lead.extracted_preferences['requirements']])
    
    if search_keywords:
        for product in queryset.exclude(id=lead.product.id if lead.product else None):
            score = 0
            product_text = f"{product.title} {product.description or ''}".lower()
            
            for keyword in search_keywords:
                if keyword in product_text:
                    score += 10
            
            if product.id not in product_scores:
                product_scores[product.id] = 0
            product_scores[product.id] += score

    # Get all scored products
    product_ids = list(product_scores.keys())
    
    if not product_ids:
        # No matches found - return all products ordered by creation date
        return list(queryset[:limit])
    
    # Sort by score (descending)
    sorted_ids = sorted(product_ids, key=lambda x: product_scores[x], reverse=True)
    
    # Get products in score order
    products_dict = {p.id: p for p in queryset.filter(id__in=sorted_ids)}
    recommended = [products_dict[pid] for pid in sorted_ids if pid in products_dict]
    
    # Format for API
    formatted_recs = []
    for p in recommended[:limit]:
        formatted_recs.append({
            'id': p.id,
            'title': p.title,
            'description': p.description,
            'recommendation_score': product_scores.get(p.id, 0)
        })
    
    return formatted_recs


def get_recommendation_score(product, lead):
    """
    Get recommendation score for a specific product-lead pair
    
    Args:
        product: Product instance
        lead: Lead instance
    
    Returns:
        int: Recommendation score 0-100
    """
    if lead.product == product:
        return 100
        
    score = 0
    search_keywords = []
    if lead.product_interested:
        search_keywords.append(lead.product_interested.lower())
    
    if lead.extracted_preferences and 'requirements' in lead.extracted_preferences:
        search_keywords.extend([r.lower() for r in lead.extracted_preferences['requirements']])
    
    product_text = f"{product.title} {product.description or ''}".lower()
    for keyword in search_keywords:
        if keyword in product_text:
            score += 10
            
    return min(100, score)

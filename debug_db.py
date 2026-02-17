import os
import sys
import django

# Setup Django environment
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'calling_agent.settings')
django.setup()

from django.db import connection
from data_management.models import Product, Lead
from calls.models import Call, ProductDemo

def check_db():
    print("Checking Database Schema and Data...")
    
    tables = connection.introspection.table_names()
    print(f"\nExisting tables: {len(tables)}")
    
    apps_tables = {
        'data_management_product': 'Product',
        'data_management_lead': 'Lead',
        'calls_call': 'Call',
        'calls_productdemo': 'ProductDemo'
    }
    
    for table_name, model_name in apps_tables.items():
        exists = table_name in tables
        print(f"Table '{table_name}' ({model_name}): {'✓ EXISTS' if exists else '✗ MISSING'}")
        
        if exists:
            try:
                # Get count
                from django.apps import apps
                if '_' in table_name:
                    app_label, model_name_low = table_name.split('_', 1)
                    # Handle some exceptions in naming if needed
                
                # Direct SQL count to avoid model issues
                with connection.cursor() as cursor:
                    cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                    count = cursor.fetchone()[0]
                print(f"  - Record count: {count}")
            except Exception as e:
                print(f"  - Error querying table: {e}")

if __name__ == "__main__":
    check_db()

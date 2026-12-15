import json

# In-memory dummy database of orders and customers
MOCK_ORDERS = {
    "ORD-9821": {
        "order_id": "ORD-9821",
        "customer_id": "CUST-101",
        "item": "Noise-Canceling Headphones",
        "amount_usd": 249.99,
        "status": "Delivered",
        "days_since_delivery": 2,
        "is_fragile": True,
    },
    "ORD-7740": {
        "order_id": "ORD-7740",
        "customer_id": "CUST-102",
        "item": "Mechanical Keyboard",
        "amount_usd": 120.00,
        "status": "In Transit",
        "days_since_delivery": 0,
        "days_delayed": 6,
        "is_fragile": False,
    },
    "ORD-5512": {
        "order_id": "ORD-5512",
        "customer_id": "CUST-103",
        "item": "Smart Fitness Watch",
        "amount_usd": 199.00,
        "status": "Delivered",
        "days_since_delivery": 42,
        "is_fragile": False,
    },
}

MOCK_CUSTOMERS = {
    "CUST-101": {"customer_id": "CUST-101", "name": "Aarav Sharma", "tier": "VIP", "lifetime_orders": 18},
    "CUST-102": {"customer_id": "CUST-102", "name": "Priya Nair", "tier": "Standard", "lifetime_orders": 3},
    "CUST-103": {"customer_id": "CUST-103", "name": "Rohan Verma", "tier": "Standard", "lifetime_orders": 1},
}


# --- Actual Python Functions (Tools) ---

def get_order_status(order_id: str) -> str:
    """Fetches order details by order_id from the order database."""
    clean_id = order_id.strip().upper()
    if not clean_id.startswith("ORD-"):
        clean_id = f"ORD-{clean_id}"

    order = MOCK_ORDERS.get(clean_id)
    if not order:
        return json.dumps({"error": f"Order '{clean_id}' not found in database."})
    return json.dumps(order)


def get_customer_tier(customer_id: str) -> str:
    """Fetches customer loyalty tier and order history by customer_id."""
    clean_id = customer_id.strip().upper()
    customer = MOCK_CUSTOMERS.get(clean_id)
    if not customer:
        return json.dumps({"error": f"Customer '{clean_id}' not found."})
    return json.dumps(customer)


# --- Tool Registry & OpenAI JSON Schemas ---

AVAILABLE_TOOLS = {
    "get_order_status": get_order_status,
    "get_customer_tier": get_customer_tier,
}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_order_status",
            "description": "Retrieve order status, item price, delivery timeline, and customer_id using an order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order identifier, e.g., 'ORD-9821' or '9821'."
                    }
                },
                "required": ["order_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_customer_tier",
            "description": "Retrieve the customer's loyalty tier (VIP or Standard) and lifetime order count using customer_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "customer_id": {
                        "type": "string",
                        "description": "The customer identifier returned by get_order_status, e.g., 'CUST-101'."
                    }
                },
                "required": ["customer_id"],
            },
        },
    },
]
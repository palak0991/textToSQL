"""Create and fill a demo e-commerce database.  Usage:  python seed.py"""
from __future__ import annotations

import datetime as dt
import random
from decimal import Decimal

from sqlalchemy import (Column, Date, ForeignKey, Integer, MetaData, Numeric,
                        String, Table, create_engine, insert)

FIRST = ["Aarav", "Priya", "Rohan", "Ananya", "Vikram", "Sneha", "Arjun", "Meera", "Karan", "Isha",
         "Liam", "Emma", "Noah", "Olivia", "Lucas", "Mia", "Ethan", "Sofia", "Mateo", "Chloe"]
LAST = ["Sharma", "Verma", "Patel", "Iyer", "Singh", "Reddy", "Nair", "Gupta",
        "Smith", "Brown", "Garcia", "Martin", "Lopez", "Kim", "Nguyen", "Mueller"]
PLACES = [("Bhopal", "India"), ("Mumbai", "India"), ("Bengaluru", "India"), ("Delhi", "India"),
          ("London", "UK"), ("Manchester", "UK"), ("New York", "USA"), ("Austin", "USA"),
          ("Berlin", "Germany"), ("Toronto", "Canada")]
PRODUCTS = [
    ("Wireless Mouse", "Electronics", 19.99), ("Mechanical Keyboard", "Electronics", 79.00),
    ("USB-C Hub", "Electronics", 34.50), ("Noise-Cancelling Headphones", "Electronics", 149.00),
    ("27-inch Monitor", "Electronics", 229.00), ("Webcam HD", "Electronics", 44.90),
    ("Laptop Stand", "Accessories", 29.00), ("Desk Mat", "Accessories", 15.50),
    ("Phone Stand", "Accessories", 9.99), ("Cable Organizer", "Accessories", 7.49),
    ("Backpack", "Accessories", 59.00), ("Water Bottle", "Home", 14.00),
    ("Desk Lamp", "Home", 32.00), ("Coffee Mug", "Home", 8.99), ("Notebook Pack", "Stationery", 12.00),
    ("Gel Pens (12)", "Stationery", 6.50), ("Sticky Notes", "Stationery", 4.25),
    ("Whiteboard", "Stationery", 38.00), ("Ergonomic Chair", "Furniture", 289.00),
    ("Standing Desk", "Furniture", 449.00),
]
STATUSES = ["delivered", "shipped", "pending", "cancelled"]
WEIGHTS = [0.70, 0.12, 0.08, 0.10]


def seed(url: str, n_customers: int = 200, n_orders: int = 1500, rng_seed: int = 42,
         today: dt.date | None = None) -> None:
    rnd = random.Random(rng_seed)
    engine = create_engine(url)
    md = MetaData()
    customers = Table("customers", md,
                      Column("id", Integer, primary_key=True),
                      Column("name", String(100), nullable=False),
                      Column("email", String(150), nullable=False),
                      Column("city", String(80)), Column("country", String(60)),
                      Column("signup_date", Date))
    products = Table("products", md,
                     Column("id", Integer, primary_key=True),
                     Column("name", String(120), nullable=False),
                     Column("category", String(60)),
                     Column("price", Numeric(10, 2), nullable=False),
                     Column("stock", Integer))
    orders = Table("orders", md,
                   Column("id", Integer, primary_key=True),
                   Column("customer_id", Integer, ForeignKey("customers.id"), nullable=False),
                   Column("order_date", Date, nullable=False),
                   Column("status", String(20), nullable=False))
    order_items = Table("order_items", md,
                        Column("id", Integer, primary_key=True),
                        Column("order_id", Integer, ForeignKey("orders.id"), nullable=False),
                        Column("product_id", Integer, ForeignKey("products.id"), nullable=False),
                        Column("quantity", Integer, nullable=False),
                        Column("unit_price", Numeric(10, 2), nullable=False))

    today = today or dt.date.today()  # pass a fixed date for reproducible eval data
    cust_rows = []
    for i in range(1, n_customers + 1):
        first, last = rnd.choice(FIRST), rnd.choice(LAST)
        city, country = rnd.choice(PLACES)
        cust_rows.append(dict(id=i, name=f"{first} {last}", email=f"{first}.{last}{i}@example.com".lower(),
                              city=city, country=country,
                              signup_date=today - dt.timedelta(days=rnd.randint(30, 700))))
    prod_rows = [dict(id=i, name=n, category=c, price=Decimal(str(p)), stock=rnd.randint(0, 300))
                 for i, (n, c, p) in enumerate(PRODUCTS, start=1)]

    order_rows, item_rows, item_id = [], [], 1
    for oid in range(1, n_orders + 1):
        cust = rnd.choice(cust_rows)
        earliest = max(cust["signup_date"], today - dt.timedelta(days=365))
        odate = earliest + dt.timedelta(days=rnd.randint(0, max((today - earliest).days, 0)))
        order_rows.append(dict(id=oid, customer_id=cust["id"], order_date=odate,
                               status=rnd.choices(STATUSES, WEIGHTS)[0]))
        for prod in rnd.sample(prod_rows, rnd.randint(1, 4)):
            item_rows.append(dict(id=item_id, order_id=oid, product_id=prod["id"],
                                  quantity=rnd.randint(1, 3), unit_price=prod["price"]))
            item_id += 1

    md.drop_all(engine)
    md.create_all(engine)
    with engine.begin() as conn:
        conn.execute(insert(customers), cust_rows)
        conn.execute(insert(products), prod_rows)
        conn.execute(insert(orders), order_rows)
        conn.execute(insert(order_items), item_rows)
    print(f"Seeded {len(cust_rows)} customers, {len(prod_rows)} products, "
          f"{len(order_rows)} orders, {len(item_rows)} order items.")


if __name__ == "__main__":
    from core.config import get_settings
    seed(get_settings().seed_database_url)

import time
import uuid
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import random
import folium
from streamlit_folium import st_folium
from math import radians, sin, cos, sqrt, atan2
import requests
import supabase
import json

st.set_page_config(
    page_title="Community Share Hub",
    page_icon="🤝",
    layout="wide"
)


@st.cache_resource
def init_supabase():
    client = supabase.create_client(
        supabase_url=st.secrets["url"],
        supabase_key=st.secrets["key"]
    )
    return client


supabase_client = init_supabase()


def normalize_record(record, table_name):

    pk_aliases = {
        'users': ['user_id', 'id'],
        'needs': ['need_id', 'id'],
        'donations': ['donation_id', 'id'],
        'reviews': ['review_id', 'id']
    }

    aliases = pk_aliases.get(table_name, ['id'])


    for alias in aliases:
        if alias in record:
            record['id'] = record[alias]
            break

    return record


# Database functions
def get_all_users():
    try:
        response = supabase_client.table('users').select('*').execute()
        rows = response.data or []
        out = {}
        for r in rows:
            rec = normalize_record(r, "users")
            out[rec["id"]] = rec
        return out
    except Exception as e:
        st.error(f"Error loading users: {e}")
        return {}


def get_all_needs():
    try:
        response = supabase_client.table('needs').select('*').execute()
        rows = response.data or []
        return [normalize_record(r, "needs") for r in rows]
    except Exception as e:
        st.error(f"Error loading needs: {e}")
        return []


def get_all_donations():
    try:
        response = supabase_client.table('donations').select('*').execute()
        rows = response.data or []
        return [normalize_record(r, "donations") for r in rows]
    except Exception as e:
        st.error(f"Error loading donations: {e}")
        return []


def get_all_reviews():
    """Get all reviews from Supabase"""
    try:
        response = supabase_client.table('reviews').select('*').execute()
        reviews_dict = {}
        for review in response.data:
            reviewee_id = review['reviewee_id']
            if reviewee_id not in reviews_dict:
                reviews_dict[reviewee_id] = []
            reviews_dict[reviewee_id].append(review)
        return reviews_dict
    except Exception as e:
        st.error(f"Error loading reviews: {e}")
        return {}


def save_user(user_data):
    try:
        user_data_copy = user_data.copy()
        if 'join_date' in user_data_copy and isinstance(user_data_copy['join_date'], datetime):
            user_data_copy['join_date'] = user_data_copy['join_date'].isoformat()

        response = supabase_client.table('users').upsert(user_data_copy).execute()
        return True
    except Exception as e:
        st.error(f"Error saving user: {e}")
        return False


def save_need(need_data):
    try:
        need_data_copy = need_data.copy()
        if 'created_at' in need_data_copy and isinstance(need_data_copy['created_at'], datetime):
            need_data_copy['created_at'] = need_data_copy['created_at'].isoformat()

        response = supabase_client.table('needs').insert(need_data_copy).execute()
        return True
    except Exception as e:
        st.error(f"Error saving need: {e}")
        return False


def save_donation(donation_data):
    try:
        donation_data_copy = donation_data.copy()
        if isinstance(donation_data_copy.get("created_at"), datetime):
            donation_data_copy["created_at"] = donation_data_copy["created_at"].isoformat()
        if isinstance(donation_data_copy.get("expiry_date"), datetime):
            donation_data_copy["expiry_date"] = donation_data_copy["expiry_date"].isoformat()

        response = supabase_client.table("donations").insert(donation_data_copy).execute()
        return True
    except Exception as e:
        st.error(f"Error saving donation: {e}")
        return False


def save_review(review_data):
    try:
        review_data_copy = review_data.copy()
        if 'created_at' in review_data_copy and isinstance(review_data_copy['created_at'], datetime):
            review_data_copy['created_at'] = review_data_copy['created_at'].isoformat()

        response = supabase_client.table('reviews').insert(review_data_copy).execute()
        return True
    except Exception as e:
        st.error(f"Error saving review: {e}")
        return False


def update_need_status(need_id, status):
    try:
        response = supabase_client.table('needs').update({'status': status}).eq('need_id', need_id).execute()
        return True
    except Exception as e:
        st.error(f"Error updating need: {e}")
        return False


def update_donation_status(donation_id, status, claimed_by=None):
    try:
        update_data = {'status': status}
        if claimed_by:
            update_data['claimed_by'] = claimed_by

        response = supabase_client.table('donations').update(update_data).eq('donation_id', donation_id).execute()
        return True
    except Exception as e:
        st.error(f"Error updating donation: {e}")
        return False


if 'users' not in st.session_state:
    st.session_state.users = get_all_users()
if 'needs' not in st.session_state:
    st.session_state.needs = get_all_needs()
if 'donations' not in st.session_state:
    st.session_state.donations = get_all_donations()
if 'reviews' not in st.session_state:
    st.session_state.reviews = get_all_reviews()
if 'matches' not in st.session_state:
    st.session_state.matches = []


# location
def geocode_address(address):
    """Convert a full address to coordinates using OpenStreetMap Nominatim"""
    try:
        url = "https://nominatim.openstreetmap.org/search"
        params = {
            'q': address,
            'format': 'json',
            'limit': 1,
            'addressdetails': 1
        }
        headers = {
            'User-Agent': 'CommunityShareHub/1.0'
        }

        response = requests.get(url, params=params, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            if data:
                lat = float(data[0]['lat'])
                lon = float(data[0]['lon'])
                return lat, lon
    except Exception as e:
        st.error(f"Geocoding error: {e}")
    return None


def get_current_location():

    try:
        response = requests.get('https://ipinfo.io/json')
        if response.status_code == 200:
            data = response.json()
            loc = data.get('loc', '')
            if loc:
                lat, lon = loc.split(',')
                lat, lon = float(lat), float(lon)

                nominatim_url = "https://nominatim.openstreetmap.org/reverse"
                params = {
                    'lat': lat,
                    'lon': lon,
                    'format': 'json'
                }
                headers = {
                    'User-Agent': 'CommunityHub/1.0'
                }
                r = requests.get(nominatim_url, params=params, headers=headers, timeout=10)
                if r.status_code == 200:
                    place = r.json().get('display_name', 'Unknown area')
                    return (lat, lon), place

                return (lat, lon), "Unknown area"
    except Exception as e:
        st.error(f"Location error: {e}")
    return None, "Unknown area"


def calculate_distance(coord1, coord2):
    lat1, lon1 = radians(coord1[0]), radians(coord1[1])
    lat2, lon2 = radians(coord2[0]), radians(coord2[1])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(dlon / 2) ** 2
    c = 2 * atan2(sqrt(a), sqrt(1 - a))

    return 6371 * c



def register_user(name, location, max_distance, email, area_name):
    try:
        user_data = {
            'user_id': str(uuid.uuid4()),
            'name': name,
            'email': email,
            'latitude': location[0],
            'longitude': location[1],
            'area_name': area_name,
            'max_distance': max_distance,
            'rating': 5.0,
            'review_count': 0,
            'completed_transactions': 0,
            'join_date': datetime.now().isoformat()
        }

        response = supabase_client.table('users').insert(user_data).execute()
        if response.data:
            rec = normalize_record(response.data[0], "users")
            uid = rec.get("id")
            st.session_state.users[uid] = {**user_data, **rec}
            return uid
        return None
    except Exception as e:
        st.error(f"Error registering user: {e}")
        return None


def add_need(user_id, category, description, urgency, reason, quantity=1):
    try:
        need_data = {
            'need_id': str(uuid.uuid4()),
            'user_id': user_id,
            'category': category,
            'description': description,
            'reason': reason,
            'urgency': urgency,
            'quantity': quantity,
            'status': 'active',
            'created_at': datetime.now().isoformat(),
            'matched_with': None
        }

        response = supabase_client.table('needs').insert(need_data).execute()
        if response.data:
            rec = normalize_record(response.data[0], "needs")
            st.session_state.needs.append({**need_data, **rec})
            return rec.get("id")
        return None
    except Exception as e:
        st.error(f"Error adding need: {e}")
        return None


def add_donation(user_id, category, description, condition, quantity=1, expiry_date=None):
    try:
        donation_data = {
            'donation_id': str(uuid.uuid4()),
            'user_id': user_id,
            'category': category,
            'description': description,
            'condition': condition,
            'quantity': quantity,
            'expiry_date': expiry_date.isoformat() if expiry_date else None,
            'status': 'available',
            'created_at': datetime.now().isoformat(),
            'claimed_by': None
        }

        response = supabase_client.table('donations').insert(donation_data).execute()
        if response.data:
            rec = normalize_record(response.data[0], "donations")
            st.session_state.donations.append({**donation_data, **rec})
            return rec.get("id")
        return None
    except Exception as e:
        st.error(f"Error adding donation: {e}")
        return None


# Text similarity matching
def calculate_similarity(text1, text2):
    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform([text1, text2])
        similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        return similarity
    except:
        return 0.0


def get_user_location(user):
    if 'latitude' in user and 'longitude' in user:
        return (user['latitude'], user['longitude'])
    elif 'location' in user and isinstance(user['location'], (list, tuple)) and len(user['location']) == 2:
        return (user['location'][0], user['location'][1])
    else:
        return (1.3521, 103.8198)


def find_matches_for_receiver(need, donations, users):
    matches = []
    need_user = users.get(need['user_id'])
    if not need_user:
        return matches

    need_loc = get_user_location(need_user)

    for donation in donations:
        if donation['status'] != 'available':
            continue

        donation_user = users.get(donation['user_id'])
        if not donation_user:
            continue

        donor_loc = get_user_location(donation_user)

        distance = calculate_distance(need_loc, donor_loc)
        if distance > need_user.get('max_distance', 50):
            continue

        similarity = calculate_similarity(need['description'], donation['description'])
        urgency_weights = {'low': 0.8, 'medium': 1.0, 'high': 1.2, 'critical': 1.5}
        urgency_weight = urgency_weights.get(need['urgency'], 1.0)
        condition_weights = {'poor': 0.5, 'fair': 0.8, 'good': 1.0, 'excellent': 1.2, 'new': 1.5}
        condition_weight = condition_weights.get(donation['condition'], 1.0)

        match_score = (similarity * 0.8 +
                       condition_weight * 0.2 + (1 / (distance + 1)) * 0.1) * urgency_weight

        if donation['category'] == need['category']:
            matches.append({
                'need': need,
                'donation': donation,
                'distance': distance,
                'similarity': similarity,
                'match_score': match_score,
                'donor_rating': donation_user.get('rating', 5.0),
                'donor_review_count': donation_user.get('review_count', 0)
            })

    return sorted(matches, key=lambda x: x['match_score'], reverse=True)



def find_matches_for_donor(donation, needs, users):
    matches = []
    donor_user = users.get(donation['user_id'])
    if not donor_user:
        return matches

    donor_loc = get_user_location(donor_user)

    for need in needs:
        if need['status'] != 'active':
            continue

        need_user = users.get(need['user_id'])
        if not need_user:
            continue

        need_loc = get_user_location(need_user)

        distance = calculate_distance(donor_loc, need_loc)
        if distance > need_user.get('max_distance', 50):
            continue

        similarity = calculate_similarity(need['description'], donation['description'])
        category_match = 1.0 if need['category'] == donation['category'] else 0.5
        urgency_weights = {'low': 0.8, 'medium': 1.0, 'high': 1.2, 'critical': 1.5}
        urgency_weight = urgency_weights.get(need['urgency'], 1.0)
        condition_weights = {'poor': 0.5, 'fair': 0.8, 'good': 1.0, 'excellent': 1.2, 'new': 1.5}
        condition_weight = condition_weights.get(donation['condition'], 1.0)

        match_score = (similarity * 0.8 + category_match * 0.3 +
                       condition_weight * 0.2 + (1 / (distance + 1)) * 0.1) * urgency_weight

        if donation['category'] == need['category']:
            matches.append({
                'need': need,
                'donation': donation,
                'distance': distance,
                'similarity': similarity,
                'match_score': match_score,
                'receiver_rating': need_user.get('rating', 5.0),
                'receiver_review_count': need_user.get('review_count', 0),
                'receiver_reason': need['reason']
            })

    return sorted(matches, key=lambda x: x['match_score'], reverse=True)


def get_average_rating(user_id):
    reviews = st.session_state.reviews.get(user_id, [])
    if not reviews:
        return None
    total = sum(r['rating'] for r in reviews)
    return total / len(reviews)



def add_review(transaction_id, reviewer_id, reviewee_id, rating, comment):
    try:
        review_data = {
            'transaction_id': transaction_id,
            'reviewer_id': reviewer_id,
            'reviewer_name': st.session_state.users[reviewer_id]['name'],
            'reviewee_id': reviewee_id,
            'rating': rating,
            'comment': comment,
            'created_at': datetime.now().isoformat()
        }

        response = supabase_client.table('reviews').insert(review_data).execute()
        if response.data:
            new_review = response.data[0]
            review_id = new_review.get('id')

            if reviewee_id not in st.session_state.reviews:
                st.session_state.reviews[reviewee_id] = []
            st.session_state.reviews[reviewee_id].append({**review_data, "id": review_id})
            return True
        return False
    except Exception as e:
        st.error(f"Error adding review: {e}")
        return False


def create_community_map(users, needs, donations, current_user_location):
    m = folium.Map(location=current_user_location, zoom_start=12, tiles='OpenStreetMap')

    # Add current user marker
    folium.Marker(current_user_location, popup="Your Location",
                  icon=folium.Icon(color='green', icon='home', prefix='fa')).add_to(m)


    for need in needs:
        if need['status'] == 'active':
            user = users.get(need['user_id'])
            if user:
                user_loc = get_user_location(user)
                folium.Marker(user_loc, popup=f"Need: {need['category']}\n{need['description'][:50]}...",
                              icon=folium.Icon(color='red', icon='exclamation-circle', prefix='fa')).add_to(m)


    for donation in donations:
        if donation['status'] == 'available':
            user = users.get(donation['user_id'])
            if user:
                user_loc = get_user_location(user)
                folium.Marker(user_loc, popup=f"Donation: {donation['category']}\n{donation['description'][:50]}...",
                              icon=folium.Icon(color='blue', icon='gift', prefix='fa')).add_to(m)

    return m


def refresh_data():
    st.session_state.users = get_all_users()
    st.session_state.needs = get_all_needs()
    st.session_state.donations = get_all_donations()
    st.session_state.reviews = get_all_reviews()


def clear_all_data():
    try:
        # Clear all tables using proper primary keys
        supabase_client.table('reviews').delete().neq('review_id', '').execute()
        supabase_client.table('donations').delete().neq('donation_id', '').execute()
        supabase_client.table('needs').delete().neq('need_id', '').execute()
        supabase_client.table('users').delete().neq('user_id', '').execute()

        # Reset session state
        st.session_state.users = {}
        st.session_state.needs = []
        st.session_state.donations = []
        st.session_state.reviews = {}
        st.session_state.matches = []

        st.success("All data cleared successfully!")
        st.rerun()
    except Exception as e:
        st.error(f"Error clearing data: {e}")


# Main app
def main():
    st.title("🤝 Community Share Hub")
    st.markdown("### Connect needs with donations in your community")


    with st.sidebar:
        st.header("👤 Your Profile")

        # Admin tools
        with st.expander("🔧 Admin Tools"):
            if st.button("💣 Clear All Data", type="secondary"):
                if st.checkbox("I understand this will delete ALL data"):
                    clear_all_data()

        # Location setup
        st.subheader("📍 First, Set Your Location")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("📍 Auto-detect", use_container_width=True):
                coords, area = get_current_location()
                if coords:
                    st.session_state.current_location = coords
                    st.session_state.area_name = area
                    st.success(f"Detected: {area}")
                else:
                    st.error("Could not detect location")
        with col2:
            address = st.text_input("Or enter area:", placeholder="e.g., 'Ang Mo Kio'", key="address_input")
            if st.button("🔍 Find", use_container_width=True):
                if address.strip():
                    coords = geocode_address(address)
                    if coords:
                        st.session_state.current_location = coords
                        st.session_state.area_name = address
                        st.rerun()
                    else:
                        st.error("Could not find location")

        if 'current_location' not in st.session_state:
            st.session_state.current_location = (1.3521, 103.8198)
            st.session_state.area_name = "Singapore"

        st.success(f"📍 {st.session_state.area_name}")

        # Profile form
        with st.form("user_registration"):
            st.subheader("📝 Complete Profile")
            name = st.text_input("Full Name")
            email = st.text_input("Email")
            max_distance = st.slider("Max distance (km)", 1, 50, 10)

            submitted = st.form_submit_button("💾 Save Profile", use_container_width=True)
            if submitted:
                if name.strip() and email.strip():
                    user_id = register_user(name, st.session_state.current_location, max_distance, email,
                                            st.session_state.area_name)
                    if user_id:
                        st.session_state.current_user = user_id
                        st.success(f"Profile saved! Location: {st.session_state.area_name}")
                        st.rerun()
                    else:
                        st.error("Failed to register user")
                else:
                    st.error("Please provide name and email")

        if 'current_user' in st.session_state:
            user_data = st.session_state.users.get(st.session_state.current_user, {})
            if user_data:
                st.info(f"Logged in as: {user_data.get('name', 'Unknown')}")
                st.write(f"📍 Area: {user_data.get('area_name', 'Unknown')}")
                st.write(f"⭐ Rating: {user_data.get('rating', 5.0):.1f} ({user_data.get('review_count', 0)} reviews)")

            if st.button("Logout"):
                del st.session_state.current_user
                st.rerun()

    # Main content
    if 'current_user' not in st.session_state:
        st.warning("👆 Please complete your profile to continue.")
        return

    current_user = st.session_state.current_user
    user_data = st.session_state.users.get(current_user, {})

    if not user_data:
        st.error("User data not found. Please register again.")
        del st.session_state.current_user
        st.rerun()
        return

    # Refresh button
    if st.button("🔄 Refresh Data from Other Users"):
        refresh_data()
        st.success("Data refreshed!")

    # Tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🏠 Post Need", "🎁 Offer Donation", "🔍 Find Matches", "🗺️ Community Map",
        "📊 My Activities", "⭐ Rate & Review", "👥 Community Reviews"
    ])

    with tab1:
        st.header("📝 Post What You Need")
        with st.form("post_need"):
            category = st.selectbox("Category",
                                    ["Food", "Clothing", "Furniture", "Electronics", "Books", "Toys", "Baby Items",
                                     "Medical Supplies", "School Supplies", "Other"])
            description = st.text_area("Describe exactly what you need:", placeholder="Be specific...", height=80)
            reason = st.text_area("Why do you need this?", placeholder="Share your situation...", height=80)
            urgency = st.select_slider("Urgency", options=['low', 'medium', 'high', 'critical'])
            quantity = st.number_input("Quantity needed", min_value=1, value=1)

            submitted = st.form_submit_button("Post Need")
            if submitted:
                if description.strip() and reason.strip():
                    need_id = add_need(current_user, category, description, urgency, reason, quantity)
                    if need_id:
                        st.success("Need posted successfully!")
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error("Failed to post need")
                else:
                    st.error("Please provide both what you need and why you need it.")

    with tab2:
        st.header("🎁 Offer Something to Give")
        with st.form("post_donation"):
            category = st.selectbox("Category",
                                    ["Food", "Clothing", "Furniture", "Electronics", "Books", "Toys", "Baby Items",
                                     "Medical Supplies", "School Supplies", "Other"], key="donation_category")
            description = st.text_area("Describe exactly what you're giving:", placeholder="Be specific...", height=100)
            condition = st.select_slider("Condition", options=['poor', 'fair', 'good', 'excellent', 'new'])
            quantity = st.number_input("Quantity available", min_value=1, value=1, key="donation_quantity")
            # Show expiry date only for Food, with None option
            if category == "Food":
                expiry_date = st.date_input("Expiry date (if applicable)")
            else:
                expiry_date = None
                st.text("Expiry date: Not applicable")

            submitted = st.form_submit_button("Post Donation")
            if submitted:
                if description.strip():
                    donation_id = add_donation(current_user, category, description, condition, quantity, expiry_date)
                    if donation_id:
                        st.success("Donation posted successfully!")
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error("Failed to post donation")
                else:
                    st.error("Please provide a description.")

    with tab3:
        st.header("🔍 Find Matches")
        perspective = st.radio("View matches as:",
                               ["👤 Looking for items I need", "🎁 Looking for people who need my donations"],
                               horizontal=True)

        if perspective == "👤 Looking for items I need":
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Your Active Needs")
                user_needs = [n for n in st.session_state.needs
                              if n.get('user_id') == current_user and n.get('status') == 'active']

                if not user_needs:
                    st.info("You don't have any active needs. Post one in the 'Post Need' tab!")
                else:
                    for need in user_needs:
                        with st.expander(f"📋 {need['category']} - {need['description'][:50]}..."):
                            st.write(f"**Urgency:** {need['urgency'].title()}")
                            st.write(f"**Quantity:** {need['quantity']}")
                            st.write(f"**Your Reason:** {need['reason']}")

                            matches = find_matches_for_receiver(need, st.session_state.donations,
                                                                st.session_state.users)

                            if matches:
                                st.subheader(f"🎯 {len(matches)} Potential Match(es) Found")
                                for i, match in enumerate(matches[:5]):
                                    donation = match['donation']
                                    donor = st.session_state.users.get(donation['user_id'], {})

                                    with st.container():
                                        col_a, col_b, col_c = st.columns([3, 1, 1])
                                        with col_a:
                                            st.write(f"**{donation['category']}**")
                                            st.write(f"*{donation['description']}*")
                                            st.write(f"Condition: {donation['condition'].title()}")
                                            st.write(f"From: {donor.get('area_name', 'Unknown')}")
                                        with col_b:
                                            st.write(f"**{match['distance']:.1f} km**")
                                            st.write(f"Match: {match['match_score']:.2f}")
                                        with col_c:
                                            st.write(f"**{donor.get('rating', 5.0):.1f} ⭐**")
                                            st.write(f"({donor.get('review_count', 0)} reviews)")
                                            if st.button("Contact", key=f"contact_donor_{i}"):
                                                st.info(
                                                    f"**Contact {donor.get('name', 'Unknown')}**\n\nEmail: {donor.get('email', 'No email')}")
                            else:
                                st.warning("No matches found yet. Check back later!")
        else:
            col1, col2 = st.columns([2, 1])
            with col1:
                st.subheader("Your Available Donations")
                user_donations = [d for d in st.session_state.donations
                                  if d.get('user_id') == current_user and d.get('status') == 'available']

                if not user_donations:
                    st.info("You don't have any available donations. Post one in the 'Offer Donation' tab!")
                else:
                    for donation in user_donations:
                        with st.expander(f"🎁 {donation['category']} - {donation['description'][:50]}..."):
                            st.write(f"**Condition:** {donation['condition'].title()}")
                            st.write(f"**Quantity:** {donation['quantity']}")

                            matches = find_matches_for_donor(donation, st.session_state.needs, st.session_state.users)

                            if matches:
                                for i, match in enumerate(matches[:5]):
                                    need = match['need']
                                    receiver = st.session_state.users.get(need['user_id'], {})

                                    with st.container():
                                        col_a, col_b, col_c = st.columns([3, 1, 1])
                                        with col_a:
                                            st.write(f"**{need['category']} Needed**")
                                            st.write(f"*{need['description']}*")
                                            st.write(f"**Reason:** {need['reason']}")
                                            st.write(f"Urgency: {need['urgency'].title()}")
                                            st.write(f"From: {receiver.get('area_name', 'Unknown')}")
                                        with col_b:
                                            st.write(f"**{match['distance']:.1f} km**")
                                            st.write(f"Match: {match['match_score']:.2f}")
                                        with col_c:
                                            st.write(f"**{receiver.get('rating', 5.0):.1f} ⭐**")
                                            st.write(f"({receiver.get('review_count', 0)} reviews)")
                                            if st.button("Contact", key=f"contact_receiver_{i}"):
                                                st.info(
                                                    f"**Contact {receiver.get('name', 'Unknown')}**\n\nEmail: {receiver.get('email', 'No email')}")
                            else:
                                st.warning("No one needs this item yet. Check back later!")

        with col2:
            st.subheader("Quick Stats")
            total_donations = len([d for d in st.session_state.donations if d.get('status') == 'available'])
            total_needs = len([n for n in st.session_state.needs if n.get('status') == 'active'])
            active_users = len(st.session_state.users)

            st.metric("Available Donations", total_donations)
            st.metric("Active Needs", total_needs)
            st.metric("Community Members", active_users)

    with tab4:
        st.header("🗺️ Community Map")
        st.markdown("### See needs and donations in your area")

        if st.session_state.users:
            current_user_loc = get_user_location(user_data)
            community_map = create_community_map(
                st.session_state.users,
                st.session_state.needs,
                st.session_state.donations,
                current_user_loc
            )
            st_folium(community_map, width=800, height=500)
            st.info("📍 **Green home** = Your location | 🔴 **Red markers** = Needs | 🔵 **Blue markers** = Donations")
        else:
            st.info("No community activity to show on map yet.")

    with tab5:
        st.header("📊 My Activities")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("My Needs")
            my_needs = [n for n in st.session_state.needs if n.get('user_id') == current_user]
            for need in my_needs:
                status_color = "🟢" if need.get('status') == 'active' else "🔴"
                created_at = need.get('created_at', datetime.now())
                if isinstance(created_at, str):
                    try:
                        created_at = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    except:
                        created_at = datetime.now()

                st.write(f"{status_color} **{need['category']}**")
                st.write(f"*{need['description'][:60]}...*")
                st.caption(f"Status: {need.get('status', 'unknown')} | Created: {created_at.strftime('%Y-%m-%d')}")

        with col2:
            st.subheader("My Donations")
            my_donations = [d for d in st.session_state.donations if d.get('user_id') == current_user]
            for donation in my_donations:
                status_color = "🟢" if donation.get('status') == 'available' else "🔴"
                created_at = donation.get('created_at', datetime.now())
                if isinstance(created_at, str):
                    try:
                        created_at = datetime.fromisoformat(created_at.replace('Z', '+00:00'))
                    except:
                        created_at = datetime.now()

                st.write(f"{status_color} **{donation['category']}**")
                st.write(f"*{donation['description'][:60]}...*")
                st.caption(f"Condition: {donation['condition']} | Status: {donation.get('status', 'unknown')}")
                st.caption(f"Created: {created_at.strftime('%Y-%m-%d')}")

    with tab6:
        st.header("⭐ Rate & Review")
        col1, col2 = st.columns(2)

        with col1:
            with st.form("complete_transaction"):
                st.write("Mark a need as fulfilled")
                need_options = [f"{n['description'][:30]}..."
                                for n in st.session_state.needs
                                if n.get('user_id') == current_user and n.get('status') == 'active']

                selected_need = st.selectbox("Select need to complete",
                                             need_options if need_options else ["No active needs"])

                submitted_complete = st.form_submit_button("Mark as Fulfilled")
                if submitted_complete and selected_need != "No active needs":
                    for need in st.session_state.needs:
                        if need['description'].startswith(selected_need.replace('...', '')):
                            need['status'] = 'fulfilled'
                            if update_need_status(need['need_id'], 'fulfilled'):
                                st.success("Need marked as fulfilled!")
                                time.sleep(2)
                                st.rerun()
                            break
        with col2:
            with st.form("review_user"):
                st.write("Leave a review for someone")


                user_options = [data['name'] for uid, data in st.session_state.users.items()
                                if uid != current_user]


                name_to_uid = {data['name']: uid for uid, data in st.session_state.users.items()
                               if uid != current_user}

                selected_user_name = st.selectbox("Select user to review",
                                                  user_options if user_options else ["No users available"])

                rating = st.slider("Rating", 1, 5, 5)
                comment = st.text_area("Comment (optional)")

                submitted_review = st.form_submit_button("Submit Review")
                if submitted_review and selected_user_name != "No users available":
                    reviewee_id = name_to_uid[selected_user_name]
                    transaction_id = f"trans_{len(st.session_state.matches) + 1}"

                    if add_review(transaction_id, current_user, reviewee_id, rating, comment):
                        st.success("Review submitted!")
                        time.sleep(2)
                        st.rerun()
                    else:
                        st.error("Failed to submit review")

    with tab7:
        st.header("👥 Community Reviews")
        for user_id, reviews in st.session_state.reviews.items():
            user = st.session_state.users.get(user_id)
            if not user:
                continue

            avg_rating = get_average_rating(user_id)
            st.subheader(f"{user['name']} ({user.get('area_name', 'Unknown')})")

            if avg_rating is not None:
                st.write(f"⭐ Average Rating: {avg_rating:.1f} ({len(reviews)} reviews)")
            else:
                st.write("No reviews yet.")

            for review in reviews:
                st.write(
                    f"- {review['reviewer_name']} rated {review['rating']} ⭐: {review.get('comment', 'No comment')}")



if __name__ == "__main__":
    main()
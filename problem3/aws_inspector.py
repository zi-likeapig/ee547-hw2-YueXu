import argparse, json, sys, os
from datetime import datetime, timezone
import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError


def get_iso_utc_timestamp():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


# argv: python aws_inspector.py [--region REGION] [--output OUTPUT_FILE] [--format json|table]
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--format", choices=["json", "table"], default="json")
    return p.parse_args()


def verify_authentication():
    try:
        sts = boto3.client("sts")
        who = sts.get_caller_identity() # ask AWS who we are
        return {
            "account_id": who["Account"],   # AWS account ID
            "user_id": who["UserId"],       # unique identifier of the calling entity
            "user_arn": who["Arn"]          # Amazon Resource Name (ARN) of the calling entity
        }
    except Exception as e:
        print(f"[ERROR] AWS authentication failed: {e}", file=sys.stderr)
        sys.exit(1)


def validate_region(user_region):
    if not user_region:
        return None
    valid = set(boto3.session.Session().get_available_regions("ec2"))
    if user_region not in valid:
        print(f"[ERROR] Invalid region: {user_region}", file=sys.stderr)
        sys.exit(1)
    return user_region

    
def make_session(region):
    cfg = Config(
        retries={'max_attempts': 2, 'mode': 'standard'},
        read_timeout=10, 
        connect_timeout=5
    )
    session = boto3.session.Session(region_name=region) # use region create session
    return session, cfg


# datetime to ISO-8601 with Z
def _to_iso_z(dt):
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def collect_iam_users(session, cfg):
    users = []
    try:
        iam = session.client("iam", config=cfg)

        paginator = iam.get_paginator("list_users")
        for page in paginator.paginate():
            for u in page.get("Users", []):
                name = u["UserName"]

                # get last activity(if have)
                last_used_iso = None
                try:
                    # need iam:GetUser
                    gu = iam.get_user(UserName=name)
                    last_used = gu.get("User", {}).get("PasswordLastUsed")
                    if last_used:
                        last_used_iso = _to_iso_z(last_used)
                except Exception as e:
                    print(f"[WARNING] GetUser failed for {name}: {e}", file=sys.stderr)

                # get attached policies
                attached = []
                try:
                    # need iam:ListAttachedUserPolicies
                    resp = iam.list_attached_user_policies(UserName=name)  
                    for p in resp.get("AttachedPolicies", []):
                        attached.append({"policy_name": p["PolicyName"], "policy_arn": p["PolicyArn"]})
                except Exception as e:
                    print(f"[WARNING] ListAttachedUserPolicies failed for {name}: {e}", file=sys.stderr)

                users.append({
                    "username": name,
                    "user_id": u["UserId"],
                    "arn": u["Arn"],
                    "create_date": _to_iso_z(u["CreateDate"]),
                    "last_activity": last_used_iso,
                    "attached_policies": attached
                })
    except Exception as e:
        print("[WARNING] Access denied for IAM operations - skipping user enumeration", file=sys.stderr)

    return users


def collect_ec2_instances(session, cfg, region):
    instances = []
    try:
        if not region:
            print("[WARNING] No region configured; skipping EC2 enumeration", file=sys.stderr)
            return instances
        
        ec2 = session.client("ec2", config=cfg, region_name=region)

        ami_ids = set()
        paginator = ec2.get_paginator("describe_instances")
        for page in paginator.paginate():
            for r in page.get("Reservations", []):
                for i in r.get("Instances", []):
                    ami_id = i.get("ImageId")
                    if ami_id:
                        ami_ids.add(ami_id)

                    tags = {t["Key"]: t["Value"] for t in i.get("Tags", [])} if i.get("Tags") else {}
                    
                    instances.append({
                        "instance_id": i["InstanceId"],
                        "instance_type": i["InstanceType"],
                        "state": i["State"]["Name"],
                        "public_ip": i.get("PublicIpAddress"),
                        "private_ip": i.get("PrivateIpAddress"),
                        "availability_zone": i["Placement"]["AvailabilityZone"],
                        "launch_time": _to_iso_z(i["LaunchTime"]),
                        "ami_id": ami_id,
                        "ami_name": None,  # to be filled below
                        "security_groups": [sg["GroupId"] for sg in i.get("SecurityGroups", [])],
                        "tags": tags
                    })

        if not instances:
            print(f"[WARNING] No EC2 instances found in {region}", file=sys.stderr)
            return instances
        
        # get AMI names (need ec2:DescribeImages)
        ami_name_map = {}
        if ami_ids:
            try:
                ids = list(ami_ids)
                for k in range(0, len(ids), 100):
                    chunk = ids[k:k+100]
                    resp = ec2.describe_images(ImageIds=chunk)
                    for img in resp.get("Images", []):
                        ami_name_map[img["ImageId"]] = img.get("Name")
            except Exception as e:
                print(f"[WARNING] DescribeImages failed: {e}", file=sys.stderr)
        
        for inst in instances:
            if inst["ami_id"] in ami_name_map:
                inst["ami_name"] = ami_name_map[inst["ami_id"]]

    except Exception as e:
        print("[WARNING] Access denied for EC2 operations - skipping instance enumeration", file=sys.stderr)

    return instances


def collect_s3_buckets(session, cfg):
    buckets = []
    try:
        s3 = session.client("s3", config=cfg)

        raw_buckets = s3.list_buckets().get("Buckets", [])

        for b in raw_buckets:
            name = b["Name"]

            # get bucket region (need s3:GetBucketLocation)
            try:
                loc = s3.get_bucket_location(Bucket=name).get("LocationConstraint")
                region = loc or "us-east-1"
            except Exception as e:
                print(f"[WARNING] GetBucketLocation failed for {name}: {e}", file=sys.stderr)
                region = None 

            # get object count and total size (need s3:ListBucket)
            count, size = 0, 0
            if region:
                try:
                    s3_reg = session.client("s3", region_name=region, config=cfg)
                    token = None
                    while True:
                        kw = {"Bucket": name, "MaxKeys": 1000}
                        if token:
                            kw["ContinuationToken"] = token
                        resp = s3_reg.list_objects_v2(**kw)
                        for obj in resp.get("Contents", []) or []:
                            count += 1
                            size += obj.get("Size", 0)
                        token = resp.get("NextContinuationToken")
                        if not token:
                            break
                except ClientError as e:
                    code = e.response.get("Error", {}).get("Code")
                    if code == "AccessDenied":
                        print(f"[ERROR] Failed to access S3 bucket '{name}': Access Denied", file=sys.stderr)  # 示例原文格式
                    else:
                        msg = e.response.get("Error", {}).get("Message", str(e))
                        print(f"[WARNING] ListObjects failed for {name}: {code or msg}", file=sys.stderr)
                except Exception as e:
                    print(f"[WARNING] ListObjects failed for {name}: {e}", file=sys.stderr)

            buckets.append({
                "bucket_name": name,
                "creation_date": _to_iso_z(b["CreationDate"]),
                "region": region,
                "object_count": count,
                "size_bytes": size
            })

        if not raw_buckets:
            print("[WARNING] No S3 buckets found", file=sys.stderr)

    except Exception as e:
        print(f"[WARNING] S3 enumeration skipped: {e}", file=sys.stderr)

    return buckets


# get protocol, port range, endpoints from a permission dict
def _proto(p):
    ip = p.get("IpProtocol")
    return "all" if ip in (None, "-1") else ip

def _port_range(p):
    # if FromPort or ToPort is None, means all ports
    fp, tp = p.get("FromPort"), p.get("ToPort")
    if fp is None or tp is None:
        return "all"
    if fp == tp:
        return f"{fp}"
    return f"{fp}-{tp}"

def _endpoints(p):
    addrs = []
    # IPv4
    addrs += [x.get("CidrIp") for x in p.get("IpRanges", []) if x.get("CidrIp")]
    # IPv6
    addrs += [x.get("CidrIpv6") for x in p.get("Ipv6Ranges", []) if x.get("CidrIpv6")]
    # Prefix list (VPC endpoint/service prefix)
    addrs += [x.get("PrefixListId") for x in p.get("PrefixListIds", []) if x.get("PrefixListId")]
    # Security group reference
    addrs += [x.get("GroupId") for x in p.get("UserIdGroupPairs", []) if x.get("GroupId")]
    return ",".join(addrs) if addrs else "-"


def collect_security_groups(session, cfg, region: str):
    sgs = []
    try:
        if not region:
            print("[WARNING] No region configured; skipping Security Group enumeration", file=sys.stderr)
            return sgs
        
        ec2 = session.client("ec2", region_name=region, config=cfg)
        paginator = ec2.get_paginator("describe_security_groups")
        any_found = False

        for page in paginator.paginate():
            for g in page.get("SecurityGroups", []):
                any_found = True
                inbound = [{
                    "protocol": _proto(p),
                    "port_range": _port_range(p),
                    "source": _endpoints(p)
                } for p in g.get("IpPermissions", [])]

                outbound = [{
                    "protocol": _proto(p),
                    "port_range": _port_range(p),
                    "destination": _endpoints(p)
                } for p in g.get("IpPermissionsEgress", [])]

                sgs.append({
                    "group_id": g["GroupId"],
                    "group_name": g.get("GroupName"),
                    "description": g.get("Description"),
                    "vpc_id": g.get("VpcId"),
                    "inbound_rules": inbound,
                    "outbound_rules": outbound
                })

        if not any_found:
            print(f"[WARNING] No Security Groups found in {region}", file=sys.stderr)

    except Exception as e:
        print(f"[WARNING] SG enumeration skipped: {e}", file=sys.stderr)

    return sgs


def build_output(account_info, region, iam_users, ec2_instances, s3_buckets, sgs):
    now = get_iso_utc_timestamp()
    return {
        "account_info": {
            "account_id": account_info["account_id"],
            "user_arn": account_info["user_arn"],
            "region": region or "(default)",
            "scan_timestamp": now,
        },
        "resources": {
            "iam_users": iam_users,
            "ec2_instances": ec2_instances,
            "s3_buckets": s3_buckets,
            "security_groups": sgs,
        },
        "summary": {
            "total_users": len(iam_users),
            "running_instances": sum(1 for i in ec2_instances if i["state"] == "running"),
            "total_buckets": len(s3_buckets),
            "security_groups": len(sgs),
        },
    }


# if format is "table", return a string
def render_table(data):
    ai = data["account_info"]
    sm = data["summary"]
    res = data["resources"]

    lines = []
    lines.append("")
    lines.append(f"AWS Account: {ai['account_id']} ({ai['region']})")
    lines.append(f"Scan Time:  {ai['scan_timestamp']}")
    lines.append("")

    # IAM
    lines.append(f"IAM USERS ({sm['total_users']} total)")
    lines.append(f"{'Username':<24} {'Create Date':<12} {'Last Activity':<16} {'Policies':<8}")
    for u in res["iam_users"]:
        create = u['create_date'][:10] if u.get('create_date') else '-'
        last   = (u['last_activity'] or '-')[:16]
        policies = len(u.get('attached_policies', []))
        lines.append(f"{u['username']:<24} {create:<12} {last:<16} {policies:<8}")


    # EC2
    lines.append("")
    running = sum(1 for i in res["ec2_instances"] if i["state"] == "running")
    stopped = sum(1 for i in res["ec2_instances"] if i["state"] == "stopped")
    lines.append(f"EC2 INSTANCES ({running} running, {stopped} stopped)")
    lines.append(f"{'Instance ID':<20} {'Type':<8} {'State':<8} {'Public IP':<16} {'Launch Time':<20}")
    for i in res["ec2_instances"][:5]:
        lt = i.get('launch_time') or ''
        lt = lt.replace('T', ' ').replace('Z', '')[:16] if lt else '-'
        lines.append(f"{i['instance_id']:<20} {i['instance_type']:<10} {i['state']:<10} {(i.get('public_ip') or '-'): <16} {lt}")

    # S3
    lines.append("")
    lines.append(f"S3 BUCKETS ({sm['total_buckets']} total)")
    lines.append(f"{'Bucket Name':<28} {'Region':<12} {'Created':<12} {'Objects':<8} {'Size(MB)'}")
    for b in res["s3_buckets"][:5]:
        size_mb = "~{:.1f}".format(b["size_bytes"]/1024/1024) if b["size_bytes"] else "~0.0"
        lines.append(f"{b['bucket_name']:<28} {b.get('region') or '-':<12} {b['creation_date'][:10]:<12} {b['object_count']:<8} {size_mb}")

    # SG
    lines.append("")
    lines.append(f"SECURITY GROUPS ({sm['security_groups']} total)")
    lines.append(f"{'Group ID':<22} {'Name':<15} {'VPC ID':<25} {'Inbound Rules'}")
    for g in res["security_groups"][:5]:
        lines.append(f"{g['group_id']:<22} {g.get('group_name') or '-':<15} {g.get('vpc_id') or '-':<25} {len(g['inbound_rules']):<8}")
    
    
    return "\n".join(lines)


def run(args):
    region = validate_region(args.region)
    account_info = verify_authentication()
    session, cfg = make_session(region)
    region_for_clients = session.region_name or os.getenv("AWS_DEFAULT_REGION")
    display_region = region_for_clients or "(default)"

    # print("Auth OK,", account_info, "region =", effective_region)
    # print("Session/config ready: retries =", cfg.retries, ", timeouts =",
    #       f"connect={cfg.connect_timeout}s, read={cfg.read_timeout}s")

    iam_users = collect_iam_users(session, cfg)
    # print(f"IAM users collected: {len(iam_users)}")
    # if iam_users:
    #     print("First user sample:", {
    #         k: iam_users[0][k] for k in ["username", "arn", "create_date", "last_activity"]
    #     })

    ec2_instances = collect_ec2_instances(session, cfg, region_for_clients)
    # print(f"EC2 instances collected: {len(ec2_instances)}")
    # if ec2_instances:
    #     print("First EC2 sample:", {
    #         k: ec2_instances[0][k] for k in [
    #             "instance_id","instance_type","state","public_ip","private_ip",
    #             "availability_zone","launch_time","ami_id","ami_name"
    #         ]
    #     })

    s3_buckets = collect_s3_buckets(session, cfg)
    # print(f"S3 buckets collected: {len(s3_buckets)}")
    # if s3_buckets:
    #     print("First S3 sample:", {
    #         k: s3_buckets[0][k] for k in ["bucket_name","creation_date","region","object_count","size_bytes"]
    #     })

    sgs = collect_security_groups(session, cfg, region_for_clients)
    # print(f"Security groups collected: {len(sgs)}")
    # if sgs:
    #     print("First SG sample:", {
    #         k: sgs[0][k] for k in ["group_id","group_name","vpc_id"]
    #     })

    output_data = build_output(account_info, display_region, iam_users, ec2_instances, s3_buckets, sgs)

    if args.format == "table":
        text = render_table(output_data)
    else:
        text = json.dumps(output_data, indent=2, ensure_ascii=False)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text)


def main():
    args = parse_args()
    run(args)

if __name__ == "__main__":
    main()
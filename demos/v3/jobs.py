import sys

from ordering import order_ids
from validation import check_id


def main():
    items = [str(check_id(int(item))) for item in sys.argv[1:]]
    print(" ".join(order_ids(items)))


if __name__ == "__main__":
    main()

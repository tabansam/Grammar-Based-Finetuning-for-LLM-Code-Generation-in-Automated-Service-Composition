def _field(name, type_="string", required=False, read_only=False, references="", enum_values=(), example="", description=""):
    return {
        "name": name, "type": type_, "description": description or name, "required": required,
        "read_only": read_only, "references": references, "enum_values": list(enum_values), "example": example,
    }


def library_model() -> dict:
    return {
        "domain": "library lending system",
        "slug": "citylibrary",
        "titles": ["City Library Lending API", "Library Circulation API"],
        "descriptions": ["Manages members, catalogue titles, copies and loans of a public library."],
        "resources": [
            {"name": "Member", "plural": "members", "parent": "", "description": "A registered library user.",
             "operations": ["list", "create", "get", "update", "delete"], "id_format": "prefixed", "id_prefix": "MEM",
             "fields": [_field("fullName", required=True, example="Ada Lovelace", description="Full name of the member"),
                        _field("email", "email", required=True, example="ada@example.org", description="Contact e-mail"),
                        _field("membershipType", "enum", required=True, enum_values=["standard", "student", "senior"], example="student", description="Membership tier"),
                        _field("status", "enum", read_only=True, enum_values=["active", "suspended", "expired"], example="active", description="Account status")],
             "filters": ["membershipType", "status"]},
            {"name": "Title", "plural": "titles", "parent": "", "description": "A catalogue entry such as a book.",
             "operations": ["list", "create", "get", "update", "replace"], "id_format": "uuid", "id_prefix": "",
             "fields": [_field("isbn", required=True, example="978-3-16-148410-0", description="ISBN-13"),
                        _field("name", required=True, example="The Analytical Engine", description="Title of the work"),
                        _field("authors", "string-array", example="Ada Lovelace, Charles Babbage", description="Author names"),
                        _field("publicationYear", "integer", example="1843", description="Year of publication")],
             "filters": ["publicationYear"]},
            {"name": "Copy", "plural": "copies", "parent": "Title", "description": "A physical copy of a title.",
             "operations": ["list", "create", "get", "delete"], "id_format": "integer", "id_prefix": "",
             "fields": [_field("barcode", required=True, example="LIB-0042-7781", description="Barcode label"),
                        _field("branchId", "reference", required=True, references="Branch", description="Branch holding the copy"),
                        _field("condition", "enum", enum_values=["new", "good", "worn", "damaged"], example="good", description="Physical condition"),
                        _field("available", "boolean", read_only=True, example="true", description="Whether the copy can be borrowed")],
             "filters": ["branchId", "available"]},
            {"name": "Branch", "plural": "branches", "parent": "", "description": "A library branch location.",
             "operations": ["list", "get"], "id_format": "integer", "id_prefix": "",
             "fields": [_field("name", required=True, example="Central Library", description="Branch name"),
                        _field("city", required=True, example="Stuttgart", description="City")],
             "filters": []},
            {"name": "Loan", "plural": "loans", "parent": "Member", "description": "A copy borrowed by a member.",
             "operations": ["list", "create", "get", "update"], "id_format": "uuid", "id_prefix": "",
             "fields": [_field("copyId", "reference", required=True, references="Copy", description="Borrowed copy"),
                        _field("dueDate", "date", required=True, example="2025-04-30", description="Return deadline"),
                        _field("status", "enum", read_only=True, enum_values=["active", "returned", "overdue"], example="active", description="Loan status"),
                        _field("fee", "number", read_only=True, example="0.0", description="Accrued late fee in EUR")],
             "filters": ["status"]},
            {"name": "Reservation", "plural": "reservations", "parent": "Member", "description": "A hold on a title.",
             "operations": ["list", "create", "get", "delete"], "id_format": "uuid", "id_prefix": "",
             "fields": [_field("titleId", "reference", required=True, references="Title", description="Reserved title"),
                        _field("pickupBranchId", "reference", required=True, references="Branch", description="Pickup branch"),
                        _field("position", "integer", read_only=True, example="3", description="Queue position")],
             "filters": []},
        ],
        "actions": [
            {"operation_id": "returnLoan", "resource": "Loan", "scope": "item", "method": "POST", "path_suffix": "return",
             "summary": "Return a borrowed copy", "description": "Marks the loan as returned and releases the copy.",
             "request_fields": [_field("returnBranchId", "reference", required=True, references="Branch", description="Branch where the copy was returned")],
             "response": "Loan"},
            {"operation_id": "renewLoan", "resource": "Loan", "scope": "item", "method": "POST", "path_suffix": "renew",
             "summary": "Renew a loan", "description": "Extends the due date if no reservation is pending.",
             "request_fields": [], "response": "Loan"},
            {"operation_id": "searchTitles", "resource": "Title", "scope": "collection", "method": "GET", "path_suffix": "search",
             "summary": "Search the catalogue", "description": "Full-text search over titles and authors.",
             "request_fields": [_field("query", required=True, example="engine", description="Search terms")],
             "response": "Title[]"},
        ],
    }


def _arg(location, name, source, input_name="", step_index=-1, response_path="", literal=None):
    return {"location": location, "name": name, "source": source, "input_name": input_name,
            "step_index": step_index, "response_path": response_path, "literal": literal}


def library_task() -> dict:
    return {
        "task": ("Member MEM-20417 wants to borrow an available copy of the title "
                 "3f6c2a1e-0d2b-4b7d-9a1c-0000000d2b4f, due on 2025-05-02, and renew the loan right away."),
        "inputs": [
            {"name": "member_id", "description": "Borrowing member", "value": "MEM-20417"},
            {"name": "title_id", "description": "Wanted title", "value": "3f6c2a1e-0d2b-4b7d-9a1c-0000000d2b4f"},
            {"name": "due_date", "description": "Due date", "value": "2025-05-02"},
        ],
        "steps": [
            {"service": "library", "operation_id": "listCopies", "purpose": "Find available copies of the title",
             "arguments": [_arg("path", "titleId", "input", "title_id"),
                           _arg("query", "available", "literal", literal=True)]},
            {"service": "library", "operation_id": "createLoan", "purpose": "Lend the first available copy to the member",
             "arguments": [_arg("path", "memberId", "input", "member_id"),
                           _arg("body", "copyId", "step", step_index=0, response_path="ITEMS_PATH"),
                           _arg("body", "dueDate", "input", "due_date")]},
            {"service": "library", "operation_id": "renewLoan", "purpose": "Renew the new loan",
             "arguments": [_arg("path", "memberId", "input", "member_id"),
                           _arg("path", "loanId", "step", step_index=1, response_path="id")]},
        ],
    }


def payments_model() -> dict:
    return {
        "domain": "online payment processing",
        "slug": "paygate",
        "titles": ["PayGate Payments API"],
        "descriptions": ["Accepts and captures card payments and issues refunds for merchants."],
        "resources": [
            {"name": "Payment", "plural": "payments", "parent": "", "description": "A payment of a customer.",
             "operations": ["list", "create", "get"], "id_format": "prefixed", "id_prefix": "PAY",
             "fields": [_field("amount", "number", required=True, example="12.5", description="Amount to charge"),
                        _field("currency", "enum", required=True, enum_values=["EUR", "USD", "GBP"], example="EUR", description="ISO currency"),
                        _field("externalReference", required=True, example="loan-4711", description="Merchant reference of the paid item"),
                        _field("status", "enum", read_only=True, enum_values=["pending", "captured", "refunded"], example="pending", description="Payment status")],
             "filters": ["status"]},
            {"name": "Refund", "plural": "refunds", "parent": "Payment", "description": "A refund of a payment.",
             "operations": ["list", "create", "get"], "id_format": "uuid", "id_prefix": "",
             "fields": [_field("amount", "number", required=True, example="5", description="Refunded amount"),
                        _field("reason", example="duplicate", description="Reason for the refund")],
             "filters": []},
        ],
        "actions": [
            {"operation_id": "capturePayment", "resource": "Payment", "scope": "item", "method": "POST", "path_suffix": "capture",
             "summary": "Capture a payment", "description": "Captures an authorized payment.",
             "request_fields": [], "response": "Payment"},
        ],
    }


def late_fee_task() -> dict:
    return {
        "task": ("Charge the late fee of loan 3f6c2a1e-1a2b-4b7d-9a1c-00000000beef of member MEM-20417 "
                 "in EUR and capture the payment."),
        "inputs": [
            {"name": "member_id", "description": "Member", "value": "MEM-20417"},
            {"name": "loan_id", "description": "Loan", "value": "3f6c2a1e-1a2b-4b7d-9a1c-00000000beef"},
        ],
        "steps": [
            {"service": "library", "operation_id": "getLoan", "purpose": "Read the accrued late fee",
             "arguments": [_arg("path", "memberId", "input", "member_id"), _arg("path", "loanId", "input", "loan_id")]},
            {"service": "pay", "operation_id": "createPayment", "purpose": "Charge the fee",
             "arguments": [_arg("body", "amount", "step", step_index=0, response_path="fee"),
                           _arg("body", "currency", "literal", literal="EUR"),
                           _arg("body", "externalReference", "step", step_index=0, response_path="id")]},
            {"service": "pay", "operation_id": "capturePayment", "purpose": "Capture the payment",
             "arguments": [_arg("path", "paymentId", "step", step_index=1, response_path="id")]},
        ],
    }

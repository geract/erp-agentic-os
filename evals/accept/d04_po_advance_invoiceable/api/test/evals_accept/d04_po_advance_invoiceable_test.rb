# frozen_string_literal: true

require "test_helper"

class D04PoAdvanceInvoiceableTest < ActiveSupport::TestCase
  setup do
    @org = create(:organization)
    set_current_tenant(@org)
    @supplier = Supplier.create!(organization: @org, name: "Aceros del Norte")
    @bank = Account.create!(organization: @org, code: "1102", name: "Bancos", account_type: "asset",
                            normal_balance: "debit")
    category = create(:product_category, organization: @org)
    product = create(:product, organization: @org, product_category: category)
    @variant = create(:product_variant, organization: @org, product: product)
  end

  teardown { clear_current_tenant }

  # 10 x $100 + IVA 16% = $1,160
  def purchase_order(**attrs)
    PurchaseOrder.create!(
      organization: @org, supplier: @supplier, number: "OC-#{SecureRandom.hex(4)}", order_date: Date.current,
      status: "authorized", payment_account: @bank,
      lines_attributes: [ { product_variant_id: @variant.id, quantity: 10, unit_price: 100, tax_rate: 16 } ],
      **attrs
    )
  end

  test "a fixed advance does not reduce what is left to invoice" do
    po = purchase_order(advance_type: "fixed", advance_value: 500)

    assert_in_delta 1160, po.remaining_invoiceable_amount.to_d, 0.001
  end

  test "with a discount, what is left to invoice is the total after discount, not after the advance" do
    po = purchase_order(discount_type: "percentage", discount_value: 10, advance_type: "percentage", advance_value: 25)

    assert_in_delta 1044, po.remaining_invoiceable_amount.to_d, 0.001
  end

  test "without an advance it is the order total" do
    po = purchase_order

    assert_in_delta 1160, po.remaining_invoiceable_amount.to_d, 0.001
  end
end
